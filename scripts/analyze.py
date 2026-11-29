"""Summarise all finished runs into tables and figures for the report.

    python scripts/analyze.py

Writes results/summary.json, results/best_setup.json and report/figs/*.png
"""

import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiments import SWEEP  # noqa

ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
LIMIT = {"CartPole-v1": 500, "Acrobot-v1": 500, "MountainCar-v0": 200}
# CartPole: longer is better (the pole stays up). Acrobot and MountainCar: shorter is better (goal reached faster)
LONGER_IS_BETTER = {"CartPole-v1": True, "Acrobot-v1": False, "MountainCar-v0": False}
# greedy evaluation return that counts as "learned", used for the steps to learn column
SOLVED_RETURN = {"CartPole-v1": 475, "Acrobot-v1": -100, "MountainCar-v0": -110}
# possible range of the episode return, used to compare the evaluation swing between environments
RETURN_RANGE = {"CartPole-v1": 500, "Acrobot-v1": 500, "MountainCar-v0": 200}
COLORS = {"dqn": "#257de0", "ddqn": "#f47230"}
LABEL = {"dqn": "DQN", "ddqn": "DDQN"}
HP_LABEL = {"gamma": "Discount factor", "eps": "Epsilon decay (steps)", "lr": "Learning rate",
            "memory": "Replay memory size", "batch": "Batch size"}
BASE_KEY = {"gamma": "gamma", "eps": "eps_decay", "lr": "lr", "memory": "memory_size", "batch": "batch_size"}

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888",
    "axes.titlesize": 10, "legend.frameon": False, "figure.dpi": 150, "axes.axisbelow": True,
})


def load():
    return [json.load(open(f)) for f in sorted((ROOT / "results" / "runs").glob("*.json"))]


def solved(env, d):
    return d >= LIMIT[env] if LONGER_IS_BETTER[env] else d < LIMIT[env]


def better(env, a, b):
    """True if mean test duration a is better than b."""
    return a > b if LONGER_IS_BETTER[env] else a < b


def steps_to_learn(run):
    """First training step where the greedy evaluation reached the solved return and the next evaluation
    also did (or it was the last evaluation), so one lucky evaluation does not count. None if never."""
    env = run["config"]["env_id"]
    log = run["eval_log"]
    for i, e in enumerate(log):
        ok_now = e["mean_return"] >= SOLVED_RETURN[env]
        ok_next = i + 1 == len(log) or log[i + 1]["mean_return"] >= SOLVED_RETURN[env]
        if ok_now and ok_next:
            return e["step"]
    return None


def group_stats(env, rs):
    """Numbers for one setting (a list of runs with different seeds)."""
    durs = [d for r in rs for d in r["test_durations"]]
    final = [d for r in rs for d in r["final_test_durations"]]
    evals = [[e["mean_return"] for e in r["eval_log"]] for r in rs]
    swing = [float(np.std(e[len(e) // 2:])) / RETURN_RANGE[env] for e in evals]
    learn = [steps_to_learn(r) for r in rs]
    # stability after the first evaluation that reached the learned level (seeds that never reached it are left out):
    # std of the evaluations from there to the end of training, and whether a later evaluation fell far below it
    late_sd, fell = [], []
    for e in evals:
        top = [i for i, v in enumerate(e) if v >= SOLVED_RETURN[env]]
        if not top:
            continue
        after = e[top[0]:]
        if len(after) > 1:  # a std needs at least two evaluations
            late_sd.append(float(np.std(after)))
        fell.append(min(after) < SOLVED_RETURN[env] - 0.35 * RETURN_RANGE[env])
    learned = [x for x in learn if x is not None]
    # mean Q of the replay batches in the last quarter of training steps
    qs = [[t["mean_q"] for t in r["train_log"]
           if t.get("mean_q") is not None and t["step"] > 0.75 * r["config"]["total_steps"]] for r in rs]
    return {
        "seeds": len(rs),
        "train_time_s": float(np.mean([r["train_time_s"] for r in rs])),
        "train_time_std": float(np.std([r["train_time_s"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
        "test_mean_duration": float(np.mean(durs)),
        "test_std_duration": float(np.std(durs)),
        "test_median_duration": float(np.median(durs)),
        "test_min_duration": int(np.min(durs)),
        "test_max_duration": int(np.max(durs)),
        "success": int(sum(solved(env, d) for d in durs)),
        "episodes_tested": len(durs),
        "final_test_mean_duration": float(np.mean(final)),
        "final_test_std_duration": float(np.std(final)),
        "final_success": int(sum(solved(env, d) for d in final)),
        "per_seed_test_mean": [r["test_mean_duration"] for r in rs],
        "per_seed_test_std": [r["test_std_duration"] for r in rs],
        "per_seed_final_mean": [r["final_test_mean_duration"] for r in rs],
        "eval_swing_second_half": float(np.mean(swing)),
        "late_eval_sd": float(np.mean(late_sd)) if late_sd else None,
        "seeds_fell_after_learning": int(sum(fell)),
        "seeds_reached": len(fell),
        "steps_to_learn": learn,
        "seeds_learned": len(learned),
        "mean_steps_to_learn": float(np.mean(learned)) if learned else None,
        "mean_q_last_quarter": float(np.mean([np.mean(q) for q in qs if q])) if any(qs) else None,
        "per_seed_mean_q_last_quarter": [float(np.mean(q)) if q else None for q in qs],
        "updates": [r.get("updates") for r in rs],
        "time_per_1000_updates_s": float(np.mean([1000 * r["train_time_s"] / r["updates"] for r in rs if r.get("updates")]))
        if any(r.get("updates") for r in rs) else None,
    }


def mean_q_at(rs, steps):
    """Mean over seeds of the replay batch Q, interpolated at the given training steps."""
    out = {}
    for step in steps:
        vals = []
        for r in rs:
            pts = [(t["step"], t["mean_q"]) for t in r["train_log"] if t.get("mean_q") is not None]
            if pts:
                x, y = zip(*pts)
                vals.append(float(np.interp(step, x, y)))
        out[str(step)] = float(np.mean(vals)) if vals else None
    return out


def sign_flip_p(diffs):
    """Exact two sided sign flip test of mean(diffs) = 0, all 2^n sign patterns."""
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    flipped = np.abs((signs * diffs).mean(axis=1))
    return float(np.mean(flipped >= abs(diffs.mean()) - 1e-12))


def summarise(runs):
    out = {"baseline": {}, "sweep": {}, "best": {}}
    by = defaultdict(list)
    for r in runs:
        c = r["config"]
        by[(c["env_id"], c["algo"], c["tag"], c.get("value", ""))].append(r)
    for env in ENVS:
        out["baseline"][env] = {}
        out["best"][env] = {}
        for algo in ["dqn", "ddqn"]:
            rs = by.get((env, algo, "baseline", ""), [])
            if rs:
                out["baseline"][env][algo] = group_stats(env, rs)
            for tag in ["best", "check_baseline"]:
                rs = by.get((env, algo, tag, ""), [])
                if rs:
                    out["best"][env][f"{algo}_{tag}"] = group_stats(env, rs)
        out["sweep"][env] = {}
        base = by.get((env, "dqn", "baseline", ""), [])
        for tag in HP_LABEL:
            key = BASE_KEY[tag]
            rows = []
            if base:
                rows.append({"value": base[0]["config"][key], "is_baseline": True, **group_stats(env, base)})
            for v in SWEEP[env][key]:
                rs = by.get((env, "dqn", tag, f"{v:g}"), [])
                if rs:
                    rows.append({"value": v, "is_baseline": False, **group_stats(env, rs)})
            out["sweep"][env][tag] = sorted(rows, key=lambda x: x["value"])
    # the baseline was trained on seeds 0 to 4 and again on seeds 5 to 9 (check_baseline), together 10 seeds
    out["baseline_10_seeds"] = {}
    for env in ENVS:
        out["baseline_10_seeds"][env] = {}
        for algo in ["dqn", "ddqn"]:
            rs = by.get((env, algo, "baseline", ""), []) + by.get((env, algo, "check_baseline", ""), [])
            rs = sorted(rs, key=lambda r: r["config"]["seed"])
            if rs:
                st = group_stats(env, rs)
                st["seed_mean_std"] = float(np.std(st["per_seed_test_mean"], ddof=1))
                st["mean_q_at_steps"] = mean_q_at(rs, [10_000, 20_000, rs[0]["config"]["total_steps"]])
                st["per_seed_success"] = [int(sum(solved(env, d) for d in r["test_durations"])) for r in rs]
                st["per_seed_final_success"] = [int(sum(solved(env, d) for d in r["final_test_durations"])) for r in rs]
                st["seeds_order"] = [r["config"]["seed"] for r in rs]
                st["time_seeds_0_4"] = float(np.mean([r["train_time_s"] for r in rs[:5]]))
                st["time_seeds_5_9"] = float(np.mean([r["train_time_s"] for r in rs[5:]])) if len(rs) > 5 else None
                out["baseline_10_seeds"][env][algo] = st
        # tests on the 10 seed means (one number per seed, so episodes of the same seed are not counted as independent)
        d = out["baseline_10_seeds"][env]
        if "dqn" in d and "ddqn" in d and d["dqn"]["seeds_order"] == d["ddqn"]["seeds_order"]:
            a, b = d["dqn"]["per_seed_test_mean"], d["ddqn"]["per_seed_test_mean"]
            out["baseline_10_seeds"][env]["tests"] = {
                "welch_p": float(stats.ttest_ind(a, b, equal_var=False).pvalue),
                "mann_whitney_p": float(stats.mannwhitneyu(a, b).pvalue),
                # the same seed gives DQN and DDQN the same first weights and test episodes, so also a paired test:
                # exact sign flip test on the 10 per seed differences
                "paired_sign_flip_p": sign_flip_p(np.array(a) - np.array(b)),
                "paired_mean_diff": float(np.mean(np.array(a) - np.array(b))),
                "levene_median_p": float(stats.levene(a, b, center="median").pvalue),
                "levene_mean_p": float(stats.levene(a, b, center="mean").pvalue),
            }
    for name, key in [("mountaincar_cartpole_setup", ("MountainCar-v0", "dqn", "cartpole_setup", "")),
                      ("mountaincar_baseline_dqn", ("MountainCar-v0", "dqn", "baseline", ""))]:
        rs = by.get(key, [])
        if rs:
            out[name] = group_stats("MountainCar-v0", rs)
            # training episodes that reached the flag before the time limit
            out[name]["train_episodes"] = [len(r["train_log"]) for r in rs]
            out[name]["train_episodes_at_flag"] = [sum(t["duration"] < 200 for t in r["train_log"]) for r in rs]
    return out, by


def pick_best(summary):
    """For every hyperparameter pick the value with the best mean test duration (best weights).
    Values closer than 2% of the episode limit count as a tie, and the tie goes to the value whose
    final weights are better, because that setting is more stable at the end of training."""
    best = {}
    for env in ENVS:
        if env not in summary["sweep"]:
            continue
        changes = {}
        tie = 0.02 * LIMIT[env]
        sign = 1 if LONGER_IS_BETTER[env] else -1
        for tag, rows in summary["sweep"][env].items():
            if not any(r["is_baseline"] for r in rows):
                continue
            top_best = max(sign * r["test_mean_duration"] for r in rows)
            close = [r for r in rows if top_best - sign * r["test_mean_duration"] <= tie]
            choice = max(close, key=lambda r: (sign * r["final_test_mean_duration"], r["is_baseline"]))
            base = next(r for r in close if r["is_baseline"]) if any(r["is_baseline"] for r in close) else None
            # keep the baseline unless the other value is clearly better on the final weights too
            if base is not None and sign * (choice["final_test_mean_duration"] - base["final_test_mean_duration"]) <= tie:
                choice = base
            if not choice["is_baseline"]:
                changes[BASE_KEY[tag]] = choice["value"]
        best[env] = changes
    return best


def fig_test_seeds(by, figdir):
    """Figure per environment: the 100 test durations of every seed, best weights and final weights."""
    for env in ENVS:
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True)
        for ax, (key, title) in zip(axes, [("test_durations", "best weights"), ("final_test_durations", "final weights")]):
            pos, data, colors, ticks = [], [], [], []
            for k, algo in enumerate(["dqn", "ddqn"]):
                rs = sorted(by.get((env, algo, "baseline", ""), []) + by.get((env, algo, "check_baseline", ""), []),
                            key=lambda r: r["config"]["seed"])
                for j, r in enumerate(rs):
                    pos.append(k * (len(rs) + 1) + j)
                    data.append(r[key])
                    colors.append(COLORS[algo])
                    ticks.append(f"{'Q' if algo == 'dqn' else 'D'}{r['config']['seed']}")
            if not data:
                continue
            bp = ax.boxplot(data, positions=pos, widths=0.6, patch_artist=True, medianprops={"color": "#222222"},
                            flierprops={"marker": "o", "ms": 2.5, "markerfacecolor": "#555555", "markeredgewidth": 0})
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c)
                patch.set_alpha(0.75)
            ax.set_xticks(pos, ticks, fontsize=6)
            ax.set_ylim(0, LIMIT[env] * 1.08)
            ax.set_title(f"{title} (100 test episodes per box)")
        axes[0].set_ylabel("Test duration (steps)")
        better_word = "higher" if LONGER_IS_BETTER[env] else "lower"
        fig.suptitle(f"{env}: test durations of every seed ({better_word} is better), Q = DQN, D = DDQN, number = seed",
                     fontsize=8.5)
        fig.tight_layout()
        fig.savefig(figdir / f"test_seeds_{env}.png")
        plt.close(fig)


def fig_test_durations(by, figdir):
    """Figure per environment: the 100 test durations of seed 0, DQN vs DDQN."""
    for env in ENVS:
        fig, ax = plt.subplots(figsize=(6.2, 2.8))
        for algo in ["dqn", "ddqn"]:
            rs = [r for r in by.get((env, algo, "baseline", ""), []) if r["config"]["seed"] == 0]
            if rs:
                d = rs[0]["test_durations"]
                ax.plot(range(1, len(d) + 1), d, color=COLORS[algo], lw=1.6,
                        label=f"{LABEL[algo]} seed 0 (mean {np.mean(d):.1f}, std {np.std(d):.1f})",
                        ls="-" if algo == "dqn" else "--")
        ax.set_xlabel("Test episode")
        ax.set_ylabel("Duration (steps)")
        ax.set_ylim(0, LIMIT[env] * 1.08)
        better_word = "higher" if LONGER_IS_BETTER[env] else "lower"
        ax.set_title(f"{env}: 100 test episodes of seed 0 ({better_word} is better)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
        fig.tight_layout()
        fig.savefig(figdir / f"test_{env}.png")
        plt.close(fig)


def fig_eval_curves(by, figdir):
    """Figure per environment: greedy evaluation return of every seed (thin) and the mean (thick)."""
    for env in ENVS:
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True)
        for ax, algo in zip(axes, ["dqn", "ddqn"]):
            rs = by.get((env, algo, "baseline", ""), []) + by.get((env, algo, "check_baseline", ""), [])
            if not rs:
                continue
            steps = [e["step"] for e in rs[0]["eval_log"]]
            vals = np.array([[e["mean_return"] for e in r["eval_log"]] for r in rs])
            for v in vals:
                ax.plot(steps, v, color=COLORS[algo], lw=0.8, alpha=0.45)
            ax.plot(steps, vals.mean(0), color=COLORS[algo], lw=2.2, label=f"mean of {len(rs)} seeds")
            ax.axhline(SOLVED_RETURN[env], color="#888888", lw=0.8, ls="--")
            ax.set_title(LABEL[algo])
            ax.set_xlabel("Training step")
            ax.legend(loc="best", fontsize=7)
        axes[0].set_ylabel("Greedy return")
        fig.suptitle(f"{env}: evaluation during training (thin = one seed, dashed = learned level)", fontsize=9)
        fig.tight_layout()
        fig.savefig(figdir / f"eval_{env}.png")
        plt.close(fig)


def fig_mean_q(by, figdir):
    """Mean Q value of the training batches, DQN vs DDQN, for the environments that have results."""
    envs = [e for e in ENVS if by.get((e, "dqn", "baseline", ""))]
    if not envs:
        return
    fig, axes = plt.subplots(1, len(envs), figsize=(2.6 * len(envs) + 0.6, 2.5), squeeze=False)
    for ax, env in zip(axes[0], envs):
        for algo in ["dqn", "ddqn"]:
            rs = by.get((env, algo, "baseline", ""), []) + by.get((env, algo, "check_baseline", ""), [])
            if not rs:
                continue
            grid = np.linspace(0, rs[0]["config"]["total_steps"], 60)
            curves = []
            for r in rs:
                pts = [(t["step"], t["mean_q"]) for t in r["train_log"] if t.get("mean_q") is not None]
                if pts:
                    x, y = zip(*pts)
                    curves.append(np.interp(grid, x, y, left=np.nan))
            if curves:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # the first grid points have no data yet
                    mean = np.nanmean(curves, 0)
                ax.plot(grid, mean, color=COLORS[algo], lw=1.8, label=LABEL[algo])
        if env == "CartPole-v1":
            # reward +1 every step and the time limit is not terminal, so a policy that never falls has Q = 1 / (1 - gamma)
            top = 1 / (1 - rs[0]["config"]["gamma"])
            ax.axhline(top, color="#888888", lw=0.8, ls="--")
            ax.text(grid[2], top * 0.93, f"never falls: {top:.0f}", fontsize=7, color="#555555", va="top")
        ax.set_title(env)
        ax.set_xlabel("Training step")
        ax.legend(fontsize=7, loc="best")
    axes[0][0].set_ylabel("Mean Q(s, a) of replay batch")
    fig.suptitle("Q value estimate during training (mean of seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(figdir / "mean_q.png")
    plt.close(fig)


def fig_sweep(summary, figdir):
    """Figure per environment: mean test duration for every hyperparameter value, best and final weights."""
    for env in ENVS:
        fig, axes = plt.subplots(1, 5, figsize=(7.4, 2.3), sharey=True)
        for ax, (tag, label) in zip(axes, HP_LABEL.items()):
            rows = summary["sweep"][env].get(tag, [])
            xs = np.arange(len(rows))
            ys = [r["test_mean_duration"] for r in rows]
            yf = [r["final_test_mean_duration"] for r in rows]
            colors = ["#257de0" if r["is_baseline"] else "#84b9f3" for r in rows]
            ax.bar(xs, ys, color=colors, width=0.7)
            ax.plot(xs, yf, "D", ms=4, color="#d6336c")
            for i, r in enumerate(rows):
                ax.plot([i] * len(r["per_seed_test_mean"]), r["per_seed_test_mean"], "o", ms=2.5, color="#333333")
            ax.set_xticks(xs, [f"{r['value']:g}" for r in rows])
            ax.set_title(label, fontsize=8)
            ax.tick_params(axis="x", labelsize=7, rotation=30)
            ax.set_ylim(0, LIMIT[env] * 1.05)
        axes[0].set_ylabel("Mean test duration")
        better_word = "higher" if LONGER_IS_BETTER[env] else "lower"
        fig.suptitle(f"{env} ({better_word} is better): bar = mean of best weights, dark bar = baseline, "
                     f"dots = seeds, red diamond = mean of final weights", fontsize=7.5)
        fig.tight_layout()
        fig.savefig(figdir / f"sweep_{env}.png")
        plt.close(fig)


def main():
    runs = load()
    summary, by = summarise(runs)
    figdir = ROOT / "report" / "figs"
    figdir.mkdir(parents=True, exist_ok=True)
    fig_test_durations(by, figdir)
    fig_test_seeds(by, figdir)
    fig_eval_curves(by, figdir)
    fig_mean_q(by, figdir)
    fig_sweep(summary, figdir)
    best = pick_best(summary)
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2))
    (ROOT / "results" / "best_setup.json").write_text(json.dumps(best, indent=2))
    print(f"{len(runs)} runs summarised")
    for part in ["baseline", "best"]:
        for env, d in summary[part].items():
            for algo, s in d.items():
                print(f"{part:8s} {env:15s} {algo:5s} seeds {s['seeds']} best {s['test_mean_duration']:.1f}+-{s['test_std_duration']:.1f} "
                      f"final {s['final_test_mean_duration']:.1f} solved {s['success']}/{s['episodes_tested']} "
                      f"time {s['train_time_s']:.0f}s learned {s['seeds_learned']}/{s['seeds']}")
    for name in ["mountaincar_cartpole_setup", "mountaincar_baseline_dqn"]:
        if name in summary:
            s = summary[name]
            print(name, "test", round(s["test_mean_duration"], 1), "flag in training", s["train_episodes_at_flag"],
                  "of", s["train_episodes"])
    print("best setup:", best)


if __name__ == "__main__":
    main()
