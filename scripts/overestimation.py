"""Measure overestimation: compare the network's Q(s, a) with the real discounted return from that state.

    python scripts/overestimation.py

For every baseline run it loads the saved weights (best and final), plays 10 greedy episodes
and for every visited state compares Q(s, a) with the discounted return the agent really got after it.
A positive gap means the network overestimates. Writes results/overestimation.json and report/figs/overestimation.png

After the time limit the real future is unknown, so a state is used only if the episode really ended
or gamma^(steps left) < 1%. In MountainCar (gamma 0.98, limit 200) this means only episodes that reached
the flag count, so a seed that never reaches the flag gives no states and is listed as excluded.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888",
    "axes.titlesize": 10, "legend.frameon": False, "figure.dpi": 150, "axes.axisbelow": True,
})
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dqn import QNetwork

ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
COLORS = {"dqn": "#257de0", "ddqn": "#f47230"}
LABEL = {"dqn": "DQN", "ddqn": "DDQN"}
EPISODES = 10


def gap_for(weights, cfg):
    """Mean Q(s, a) - G over the states where G is known well enough."""
    env = gym.make(cfg["env_id"])
    net = QNetwork(env.observation_space.shape[0], env.action_space.n, cfg["hidden"])
    net.load_state_dict(torch.load(weights, map_location="cpu"))
    net.eval()
    gamma = cfg["gamma"]
    # after the time limit the real future is unknown, so a state counts only if gamma^(steps left) < 1%
    min_left = int(np.ceil(np.log(0.01) / np.log(gamma)))
    qs, gs = [], []
    for i in range(EPISODES):
        obs, _ = env.reset(seed=3_000_000 + i)
        q_ep, rewards, done, terminated = [], [], False, False
        while not done:
            with torch.no_grad():
                q = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0]
            action = int(q.argmax())
            q_ep.append(float(q[action]))
            obs, r, terminated, truncated, _ = env.step(action)
            rewards.append(r)
            done = terminated or truncated
        g, returns = 0.0, []
        for r in reversed(rewards):
            g = r + gamma * g
            returns.append(g)
        returns.reverse()
        n = len(rewards)
        for t in range(n):
            if terminated or n - t >= min_left:
                qs.append(q_ep[t])
                gs.append(returns[t])
    env.close()
    if not qs:
        return None
    return {"q": float(np.mean(qs)), "g": float(np.mean(gs)), "gap": float(np.mean(np.array(qs) - np.array(gs))),
            "states": len(qs)}


def main():
    torch.set_num_threads(1)
    out = defaultdict(dict)
    seen = defaultdict(set)
    for f in sorted((ROOT / "results" / "runs").glob("*-baseline-s*.json")):
        run = json.load(open(f))
        cfg = run["config"]
        key = f"{cfg['env_id']}|{cfg['algo']}"
        seen[key].add(cfg["seed"])
        for kind, path in [("best", f.with_suffix(".pt")), ("final", f.with_name(f.stem + "-final.pt"))]:
            if path.exists():
                res = gap_for(path, cfg)
                if res:
                    out[key].setdefault(kind, {})[cfg["seed"]] = res
                    print(f"{run['name']:35s} {kind:5s} Q {res['q']:8.2f}  real {res['g']:8.2f}  gap {res['gap']:7.2f}")
                else:
                    print(f"{run['name']:35s} {kind:5s} no usable states (never reached the goal), excluded")
    if not out:
        print("no saved weights found in results/runs (the .pt files), nothing written")
        return
    summary = {}
    for key, kinds in out.items():
        env, algo = key.split("|")
        for kind, seeds in kinds.items():
            gaps = [v["gap"] for v in seeds.values()]
            all_seeds = sorted(seen[key])
            summary.setdefault(env, {}).setdefault(algo, {})[kind] = {
                "n_seeds": len(gaps), "excluded_seeds": [x for x in all_seeds if x not in seeds],
                "states": int(sum(v["states"] for v in seeds.values())),
                "mean_gap": float(np.mean(gaps)), "std_gap": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0,
                "mean_q": float(np.mean([v["q"] for v in seeds.values()])),
                "mean_real": float(np.mean([v["g"] for v in seeds.values()])), "per_seed": seeds}
    from scipy import stats

    for env, algos in summary.items():
        for kind in ["best", "final"]:
            a = [v["gap"] for v in algos.get("dqn", {}).get(kind, {}).get("per_seed", {}).values()]
            b = [v["gap"] for v in algos.get("ddqn", {}).get(kind, {}).get("per_seed", {}).values()]
            if len(a) > 1 and len(b) > 1:
                algos.setdefault("welch_p", {})[kind] = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    (ROOT / "results" / "overestimation.json").write_text(json.dumps(summary, indent=2))
    plot(summary)


def plot(summary):
    envs = [e for e in ENVS if e in summary]
    summary = {e: {a: v for a, v in d.items() if a != "welch_p"} for e, d in summary.items()}
    fig, axes = plt.subplots(1, len(envs), figsize=(2.6 * len(envs) + 0.6, 2.4), squeeze=False)
    for ax, env in zip(axes[0], envs):
        for j, kind in enumerate(["best", "final"]):
            for k, algo in enumerate(["dqn", "ddqn"]):
                s = summary[env].get(algo, {}).get(kind)
                if not s:
                    continue
                x = j * 2.6 + k
                ax.bar(x, s["mean_gap"], color=COLORS[algo], width=0.8, label=LABEL[algo] if j == 0 else None)
                ax.plot([x] * len(s["per_seed"]), [v["gap"] for v in s["per_seed"].values()], "o", ms=2.5, color="#333333")
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_xticks([0.5, 3.1], ["best weights", "final weights"])
        ax.set_title(env)
    axes[0][0].set_ylabel("Q(s, a) minus real return")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8)
    fig.suptitle("Overestimation: above 0 means the network thinks the state is better than it is (dots = seeds)",
                 fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    (ROOT / "report" / "figs").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "report" / "figs" / "overestimation.png", dpi=150)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:  # redraw the figure from results/overestimation.json without the weights
        plot(json.loads((ROOT / "results" / "overestimation.json").read_text()))
    else:
        main()
