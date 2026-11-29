"""Write the LaTeX tables of the report from results/summary.json, so no number is typed by hand.

    python scripts/make_tables.py

Writes report/tables/*.tex
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
HP = [("gamma", "Discount factor"), ("eps", "Epsilon decay"), ("lr", "Learning rate"),
      ("memory", "Replay memory"), ("batch", "Batch size")]
LABEL = {"dqn": "DQN", "ddqn": "DDQN"}


def signed(v, d=1):
    """Number with a sign, using a real minus sign in LaTeX."""
    return f"$-${abs(v):.{d}f}" if v < 0 else f"+{v:.{d}f}"


def num(v, d=1):
    return "-" if v is None else f"{v:.{d}f}"


def main_table(s):
    rows = []
    for env in ENVS:
        for i, algo in enumerate(["dqn", "ddqn"]):
            x = s["baseline_10_seeds"][env][algo]
            name = env if i == 0 else ""
            rows.append(f"{name} & {LABEL[algo]} & {num(x['test_mean_duration'])} $\\pm$ {num(x['test_std_duration'])} & "
                        f"{x['success']} / {x['episodes_tested']} & {num(x['final_test_mean_duration'])} $\\pm$ "
                        f"{num(x['final_test_std_duration'])} & {x['final_success']} / {x['episodes_tested']} & "
                        f"{num(x['seed_mean_std'])} \\\\")
        rows.append("\\midrule")
    return "\n".join(rows[:-1])


def env_table(s, env):
    """DQN vs DDQN with the 10 baseline seeds (0 to 4 from the study and 5 to 9 from the check)."""
    rows = []
    for algo in ["dqn", "ddqn"]:
        x = s["baseline_10_seeds"][env][algo]
        rows.append(f"{LABEL[algo]} & {num(x['time_seeds_0_4'], 0)} / {num(x['time_seeds_5_9'], 0)} & "
                    f"{x['seeds_learned']} / {x['seeds']} & {x['seeds_fell_after_learning']} / {x['seeds_reached']} & "
                    f"{num(x['late_eval_sd'])} & {' '.join(str(v) for v in x['per_seed_success'])} & "
                    f"{' '.join(str(v) for v in x['per_seed_final_success'])} \\\\")
    return "\n".join(rows)


def tests_table(s):
    rows = []
    for env in ENVS:
        t = s["baseline_10_seeds"][env].get("tests")
        if t:
            diff = t.get("paired_mean_diff")
            rows.append(f"{env} & {signed(diff)} & {t['welch_p']:.2f} & {t['mann_whitney_p']:.2f} & {t['paired_sign_flip_p']:.2f} & "
                        f"{t['levene_median_p']:.2f} & "
                        f"{t['levene_mean_p']:.3f} \\\\")
    return "\n".join(rows)


def sweep_table(s, env):
    rows = []
    for tag, label in HP:
        for i, r in enumerate(s["sweep"][env][tag]):
            v = f"{r['value']:g}"
            v = f"\\textbf{{{v}}}" if r["is_baseline"] else v
            rows.append(f"{label if i == 0 else ''} & {v} & {num(r['test_mean_duration'])} & "
                        f"{num(r['final_test_mean_duration'])} & {r['seeds_learned']} / {r['seeds']} & "
                        f"{r['seeds_fell_after_learning']} / {r['seeds_reached']} & {num(r['late_eval_sd'])} & "
                        f"{num(r['train_time_s'], 0)} \\\\")
        rows.append("\\midrule")
    return "\n".join(rows[:-1])


def best_table(s, best):
    rows = []
    for env in ENVS:
        if not best.get(env):
            continue
        for algo in ["dqn", "ddqn"]:
            for tag, name in [("check_baseline", "baseline"), ("best", "best setup")]:
                x = s["best"][env].get(f"{algo}_{tag}")
                if not x:
                    continue
                rows.append(f"{env if algo == 'dqn' and tag == 'check_baseline' else ''} & {LABEL[algo]} {name} & "
                            f"{num(x['test_mean_duration'])} & {x['success']} / {x['episodes_tested']} & "
                            f"{num(x['final_test_mean_duration'])} & {x['final_success']} / {x['episodes_tested']} \\\\")
        rows.append("\\midrule")
    return "\n".join(rows[:-1])


def over_table(o):
    rows = []
    for env in ENVS:
        if env not in o:
            continue
        cells = []
        if not all(o[env].get(a, {}).get(k) for a in ["dqn", "ddqn"] for k in ["best", "final"]):
            continue
        for kind in ["best", "final"]:
            for algo in ["dqn", "ddqn"]:
                x = o[env][algo][kind]
                cells.append(f"{signed(x['mean_gap'])} $\\pm$ {x['std_gap']:.1f} ({x.get('n_seeds', '?')})")
            cells.append(f"{o[env].get('welch_p', {}).get(kind, float('nan')):.3f}")
        rows.append(f"{env} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


def main():
    s = json.loads((ROOT / "results" / "summary.json").read_text())
    best = json.loads((ROOT / "results" / "best_setup.json").read_text())
    out = ROOT / "report" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(main_table(s) + "\n")
    for env in ENVS:
        short = env.split("-")[0].lower()
        (out / f"{short}_algos.tex").write_text(env_table(s, env) + "\n")
        (out / f"{short}_sweep.tex").write_text(sweep_table(s, env) + "\n")
    (out / "best.tex").write_text(best_table(s, best) + "\n")
    (out / "tests.tex").write_text(tests_table(s) + "\n")
    over = ROOT / "results" / "overestimation.json"
    if over.exists():
        (out / "overestimation.tex").write_text(over_table(json.loads(over.read_text())) + "\n")
    bench = ROOT / "results" / "update_benchmark.json"
    if bench.exists():
        b = json.loads(bench.read_text())
        rows = []
        for env in ENVS:
            if env not in b:
                continue
            x = b[env]
            spread = (f"{signed(x['extra_min'])}\\% to {signed(x['extra_max'])}\\%" if "extra_min" in x else "-")
            rows.append(f"{env} & {x['dqn_us']:.0f} & {x['ddqn_us']:.0f} & {signed(x['extra_percent'])}\\% & {spread} \\\\")
        (out / "benchmark.tex").write_text("\n".join(rows) + "\n")
    print("tables written to", out)


if __name__ == "__main__":
    main()
