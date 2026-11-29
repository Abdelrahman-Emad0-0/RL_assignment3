"""Train one agent from the command line.

    python scripts/train.py --env CartPole-v1 --algo ddqn --seed 0 --video
    python scripts/train.py --env Acrobot-v1 --lr 5e-4

A run with a changed hyperparameter is saved with the tag "custom" and a run without changes with the tag "manual",
so a run from the command line never replaces a result of the experiments.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dqn import default, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1", choices=["CartPole-v1", "Acrobot-v1", "MountainCar-v0"])
    p.add_argument("--algo", default="dqn", choices=["dqn", "ddqn"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int)
    p.add_argument("--gamma", type=float)
    p.add_argument("--eps-decay", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--memory", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--tag")
    p.add_argument("--video", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()

    changes = {"algo": a.algo, "seed": a.seed, "record_video": a.video}
    for key, val in [("total_steps", a.steps), ("gamma", a.gamma), ("eps_decay", a.eps_decay),
                     ("lr", a.lr), ("memory_size", a.memory), ("batch_size", a.batch)]:
        if val is not None:
            changes[key] = val
    changed = len(changes) > 3
    reserved = ("baseline", "check_baseline", "best", "cartpole_setup", "gamma", "eps", "lr", "memory", "batch")
    if a.tag and ("=" in a.tag or a.tag.split("=")[0] in reserved):
        raise SystemExit(f"the tag {a.tag} is used by the experiments or has '=', use another tag")
    # a run from the command line never uses the tags of the experiments, so it can not replace their results
    changes["tag"] = a.tag or ("custom" if changed else "manual")
    if changed:
        # put the changed values in the run name so two different custom runs never share a file
        keys = ["total_steps", "gamma", "eps_decay", "lr", "memory_size", "batch_size"]
        changes["value"] = "_".join(f"{k}{changes[k]:g}" for k in keys if k in changes)
    r = train(default(a.env, **changes), use_wandb=not a.no_wandb)
    print(f"{r['name']}: test duration {r['test_mean_duration']:.1f} +- {r['test_std_duration']:.1f}, "
          f"return {r['test_mean_return']:.1f}, train time {r['train_time_s']:.0f}s")


if __name__ == "__main__":
    main()
