"""Train one agent, test it for 100 episodes, and log everything to Weights & Biases."""

import json
import os
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from .agent import Agent
from .config import Config

ROOT = Path(__file__).resolve().parents[1]


def make_env(env_id, render_mode=None):
    return gym.make(env_id, render_mode=render_mode)


def run_greedy(agent, env, episodes, seed):
    """Play episodes with the greedy policy (no exploration). Returns (returns, durations)."""
    returns, durations = [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total, steps, done = 0.0, 0, False
        while not done:
            obs, r, terminated, truncated, _ = env.step(agent.greedy(obs))
            total += r
            steps += 1
            done = terminated or truncated
        returns.append(total)
        durations.append(steps)
    return returns, durations


def train(cfg: Config, use_wandb=True, out_dir=None, quiet=False):
    out_dir = Path(out_dir or ROOT / "results" / "runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    env = make_env(cfg.env_id)
    eval_env = make_env(cfg.env_id)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = Agent(
        obs_dim,
        n_actions,
        double=cfg.algo == "ddqn",
        gamma=cfg.gamma,
        lr=cfg.lr,
        memory_size=cfg.memory_size,
        batch_size=cfg.batch_size,
        eps_start=cfg.eps_start,
        eps_end=cfg.eps_end,
        eps_decay=cfg.eps_decay,
        target_update=cfg.target_update,
        hidden=cfg.hidden,
        learning_starts=cfg.learning_starts,
        train_freq=cfg.train_freq,
        gradient_steps=cfg.gradient_steps,
        seed=cfg.seed,
    )

    run = None
    if use_wandb:
        import wandb

        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "cmps458-a3"),
            group=cfg.env_id,
            job_type=cfg.tag,
            name=cfg.name(),
            config=cfg.to_dict(),
            dir=str(ROOT / "results"),
            reinit="finish_previous",
        )

    start = time.time()
    eval_time = 0.0
    obs, _ = env.reset(seed=cfg.seed)
    ep_return, ep_len, episode = 0.0, 0, 0
    best_eval, best_state, eval_log, train_log = -np.inf, None, [], []
    losses, qs = [], []
    for step in range(1, cfg.total_steps + 1):
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        agent.memory.add(obs, action, reward, next_obs, terminated)
        loss = agent.learn()
        if loss is not None:
            losses.append(loss)
            qs.append(agent.last_q)
        obs = next_obs
        ep_return += reward
        ep_len += 1

        if terminated or truncated:
            episode += 1
            mean_q = float(np.mean(qs)) if qs else None
            train_log.append({"step": step, "episode": episode, "return": ep_return, "duration": ep_len, "mean_q": mean_q})
            if run:
                run.log(
                    {
                        "train/episode_return": ep_return,
                        "train/episode_duration": ep_len,
                        "train/epsilon": agent.epsilon(),
                        "train/loss": float(np.mean(losses)) if losses else 0.0,
                        "train/mean_q": mean_q if mean_q is not None else 0.0,
                        "train/episode": episode,
                    },
                    step=step,
                )
            losses, qs = [], []
            obs, _ = env.reset()
            ep_return, ep_len = 0.0, 0

        if step % cfg.eval_every == 0:
            t0 = time.time()
            rets, _ = run_greedy(agent, eval_env, cfg.eval_episodes, seed=10_000 + step)
            mean_ret = float(np.mean(rets))
            eval_log.append({"step": step, "mean_return": mean_ret})
            if run:
                run.log({"eval/mean_return": mean_ret}, step=step)
            # keep the best greedy policy seen during training
            if mean_ret >= best_eval:
                best_eval = mean_ret
                best_state = {k: v.clone() for k, v in agent.q.state_dict().items()}
            eval_time += time.time() - t0
            if not quiet:
                print(f"{cfg.name()} step {step} eval {mean_ret:.1f} eps {agent.epsilon():.3f}", flush=True)

    wall_time = time.time() - start
    train_time = wall_time - eval_time  # time of acting and learning only, without the evaluation episodes
    test_env = make_env(cfg.env_id)

    # the same 100 test seeds for every run, never used in training or evaluation
    # first test the weights at the end of training, then the best weights found by the evaluations
    final_returns, final_durations = run_greedy(agent, test_env, cfg.test_episodes, seed=1_000_000)
    torch.save(agent.q.state_dict(), out_dir / f"{cfg.name()}-final.pt")
    if best_state is not None:
        agent.q.load_state_dict(best_state)
    torch.save(agent.q.state_dict(), out_dir / f"{cfg.name()}.pt")
    test_returns, test_durations = run_greedy(agent, test_env, cfg.test_episodes, seed=1_000_000)

    result = {
        "name": cfg.name(),
        "config": cfg.to_dict(),
        "train_time_s": train_time,
        "wall_time_s": wall_time,
        "updates": agent.updates,
        "episodes": episode,
        "best_eval_return": best_eval,
        "test_returns": test_returns,
        "test_durations": test_durations,
        "test_mean_return": float(np.mean(test_returns)),
        "test_std_return": float(np.std(test_returns)),
        "test_mean_duration": float(np.mean(test_durations)),
        "test_std_duration": float(np.std(test_durations)),
        "final_test_returns": final_returns,
        "final_test_durations": final_durations,
        "final_test_mean_duration": float(np.mean(final_durations)),
        "final_test_std_duration": float(np.std(final_durations)),
        "eval_log": eval_log,
        "train_log": train_log,
    }

    video_path = None
    if cfg.record_video:
        # runs from the command line save their video in videos/manual so they never replace the report videos
        experiment_tags = ("baseline", "check_baseline", "best")
        video_dir = ROOT / "videos" if cfg.tag in experiment_tags else ROOT / "videos" / "manual"
        video_path = record_video(agent, cfg, video_dir)
        result["video"] = str(video_path.relative_to(ROOT)) if video_path else None

    if run:
        import wandb

        for i, d in enumerate(test_durations):
            run.log({"test/episode": i + 1, "test/duration": d, "test/return": test_returns[i],
                     "test_final/duration": final_durations[i], "test_final/return": final_returns[i]})
        table = wandb.Table(data=[[i + 1, d, r] for i, (d, r) in enumerate(zip(test_durations, test_returns))],
                            columns=["test_episode", "duration", "return"])
        run.log({
            "test/durations_table": table,
            "test/duration_plot": wandb.plot.line(table, "test_episode", "duration", title=f"{cfg.name()} test durations"),
            "test/duration_hist": wandb.Histogram(test_durations),
        })
        run.summary.update({
            "train_time_s": train_time,
            "test_mean_duration": result["test_mean_duration"],
            "test_std_duration": result["test_std_duration"],
            "test_mean_return": result["test_mean_return"],
            "final_test_mean_duration": result["final_test_mean_duration"],
            "final_test_std_duration": result["final_test_std_duration"],
            "wall_time_s": wall_time,
            "best_eval_return": best_eval,
        })
        if video_path:
            run.log({"video": wandb.Video(str(video_path), format="mp4")})
        run.finish()

    env.close()
    eval_env.close()
    test_env.close()
    # write to a temporary file first so a run that stops in the middle never leaves a half written result
    tmp = out_dir / f"{cfg.name()}.json.tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, out_dir / f"{cfg.name()}.json")
    return result


def record_video(agent, cfg, video_dir):
    """Record one greedy test episode with the RecordVideo wrapper."""
    from gymnasium.wrappers import RecordVideo

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    prefix = f"{cfg.env_id}-{cfg.algo}"
    env = RecordVideo(
        make_env(cfg.env_id, render_mode="rgb_array"),
        str(video_dir),
        name_prefix=prefix,
        episode_trigger=lambda e: e == 0,
        disable_logger=True,
    )
    obs, _ = env.reset(seed=2_000_000)
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(agent.greedy(obs))
        done = terminated or truncated
    env.close()
    path = Path(video_dir) / f"{prefix}-episode-0.mp4"
    return path if path.exists() else None
