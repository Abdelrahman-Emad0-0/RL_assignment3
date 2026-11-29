"""Time one gradient update of DQN and DDQN, one after the other with one PyTorch thread.

    python scripts/benchmark_update.py

The training times in the runs were measured with many runs in parallel, so they have noise.
This script measures only the learning step, which is the part where DQN and DDQN differ.
Run it when nothing else is running on the machine.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dqn import Agent, default

OBS = {"CartPole-v1": (4, 2), "Acrobot-v1": (6, 3), "MountainCar-v0": (2, 3)}


def make_agent(env_id, double):
    cfg = default(env_id)
    obs_dim, n_actions = OBS[env_id]
    agent = Agent(obs_dim, n_actions, double=double, gamma=cfg.gamma, lr=cfg.lr, batch_size=cfg.batch_size,
                  hidden=cfg.hidden, memory_size=cfg.memory_size, target_update=cfg.target_update, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(cfg.memory_size):
        agent.memory.add(rng.normal(size=obs_dim), rng.integers(n_actions), -1.0, rng.normal(size=obs_dim), False)
    for _ in range(200):
        agent._update()
    return agent


def time_updates(env_id, updates=1000, repeats=9):
    """DQN and DDQN take turns so that any change in machine speed hits both the same way."""
    agents = {"dqn": make_agent(env_id, False), "ddqn": make_agent(env_id, True)}
    times = {"dqn": [], "ddqn": []}
    for i in range(repeats):
        order = ["dqn", "ddqn"] if i % 2 == 0 else ["ddqn", "dqn"]  # change who goes first every round
        for name in order:
            agent = agents[name]
            t0 = time.perf_counter()
            for _ in range(updates):
                agent._update()
            times[name].append((time.perf_counter() - t0) / updates * 1e6)
    # the extra cost of DDQN in every round, to show how much it changes between rounds
    extra = [100 * (b / a - 1) for a, b in zip(times["dqn"], times["ddqn"])]
    return float(np.median(times["dqn"])), float(np.median(times["ddqn"])), extra


def main():
    torch.set_num_threads(1)
    out = {}
    for env_id in OBS:
        dqn_us, ddqn_us, extra = time_updates(env_id)
        out[env_id] = {"dqn_us": dqn_us, "ddqn_us": ddqn_us, "extra_percent": 100 * (ddqn_us / dqn_us - 1),
                       "extra_percent_rounds": extra, "extra_min": min(extra), "extra_max": max(extra)}
        print(f"{env_id:15s} DQN {dqn_us:.0f} us  DDQN {ddqn_us:.0f} us  DDQN extra {out[env_id]['extra_percent']:.1f}%")
    (ROOT / "results" / "update_benchmark.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
