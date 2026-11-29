"""Run all experiments of the report (baselines + hyperparameter sweep).

    python scripts/run_experiments.py --workers 18
    python scripts/run_experiments.py --workers 18 --only best   # after analyze.py picked the best setup

Finished runs are skipped, so the script can be stopped and started again.
"""

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dqn import default, train

ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]

# two values around the baseline for every hyperparameter
SWEEP = {
    # 200000 is bigger than the 60000 training steps so it never removes anything, 10000 really forgets old data
    "CartPole-v1": {"gamma": [0.95, 0.999], "eps_decay": [1_000, 20_000], "lr": [1e-4, 5e-3],
                    "memory_size": [2_000, 10_000, 200_000], "batch_size": [16, 256]},
    "Acrobot-v1": {"gamma": [0.95, 0.999], "eps_decay": [1_000, 20_000], "lr": [1e-4, 5e-3],
                   "memory_size": [2_000, 10_000, 200_000], "batch_size": [16, 256]},
    "MountainCar-v0": {"gamma": [0.95, 0.995], "eps_decay": [3_000, 30_000], "lr": [1e-3, 1e-2],
                       "memory_size": [2_000, 50_000], "batch_size": [32, 512]},
}
SHORT = {"gamma": "gamma", "eps_decay": "eps", "lr": "lr", "memory_size": "memory", "batch_size": "batch"}
SEEDS = (0, 1, 2, 3, 4)
# the best setup is picked with seeds 0 to 4, so it is checked again on new seeds together with the baseline
CHECK_SEEDS = (5, 6, 7, 8, 9)
BEST_FILE = ROOT / "results" / "best_setup.json"


def best_configs(seeds=CHECK_SEEDS):
    """The best value of every hyperparameter together (written by analyze.py) and the baseline,
    for DQN and DDQN, on new seeds that were not used to pick the best setup."""
    import json

    if not BEST_FILE.exists():
        return []
    best = json.loads(BEST_FILE.read_text())
    cfgs = []
    for env, changes in best.items():
        if not changes:
            continue
        for algo in ["dqn", "ddqn"]:
            for seed in seeds:
                cfgs.append(default(env, algo=algo, seed=seed, tag="best", **changes))
                cfgs.append(default(env, algo=algo, seed=seed, tag="check_baseline"))
    return cfgs


def mountaincar_with_cartpole_setup(seed):
    """MountainCar trained with the CartPole hyperparameters, to show why MountainCar needs its own setup."""
    cp = default("CartPole-v1")
    keep = ["gamma", "lr", "memory_size", "batch_size", "eps_end", "eps_decay", "target_update", "hidden",
            "learning_starts", "train_freq", "gradient_steps"]
    return default("MountainCar-v0", algo="dqn", seed=seed, tag="cartpole_setup", **{k: getattr(cp, k) for k in keep})


def all_configs(base_seeds=SEEDS, sweep_seeds=SEEDS):
    cfgs = []
    for env in ENVS:
        for algo in ["dqn", "ddqn"]:
            for seed in base_seeds:
                cfgs.append(default(env, algo=algo, seed=seed, record_video=(seed == 0)))
    for env in ENVS:
        for key, values in SWEEP[env].items():
            for v in values:
                for seed in sweep_seeds:
                    cfgs.append(default(env, algo="dqn", seed=seed, tag=SHORT[key], value=f"{v:g}", **{key: v}))
    cfgs += [mountaincar_with_cartpole_setup(seed) for seed in sweep_seeds]
    return cfgs


def run_one(cfg):
    out = ROOT / "results" / "runs"
    path = out / f"{cfg.name()}.json"
    if path.exists():
        import json

        # skip only if the saved run used exactly the same settings, otherwise train again
        if json.loads(path.read_text()).get("config") == cfg.to_dict():
            return f"skip {cfg.name()}"
        print(f"{cfg.name()} exists with other settings, training again", flush=True)
    r = train(cfg, use_wandb=os.environ.get("NO_WANDB") != "1", quiet=True)
    return f"done {cfg.name()} test {r['test_mean_duration']:.1f} time {r['train_time_s']:.0f}s"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--only", choices=["baseline", "sweep", "best"])
    a = p.parse_args()
    cfgs = all_configs()
    if a.only == "best":
        cfgs = best_configs()
    elif a.only == "baseline":
        cfgs = [c for c in cfgs if c.tag == "baseline"]
    elif a.only == "sweep":
        cfgs = [c for c in cfgs if c.tag != "baseline"]
    print(f"{len(cfgs)} runs", flush=True)
    with Pool(a.workers) as pool:
        for msg in pool.imap_unordered(run_one, cfgs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
