"""Upload the offline WandB runs and build the shareable report.

Run this on a machine with internet, after `wandb login`:

    pip install wandb wandb-workspaces
    wandb login
    python scripts/wandb_report.py --entity YOUR_WANDB_USERNAME --skip-sync

It does two things:
1. if the runs were made offline it runs `wandb sync` on every run folder in results/wandb/
   (skip this with --skip-sync when the runs were logged online)
2. creates a WandB report with the charts per environment and prints its link
"""

import argparse
import subprocess
import warnings
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
HPARAMS = [("gamma", "gamma", "Discount factor"), ("eps", "eps_decay", "Epsilon decay"), ("lr", "lr", "Learning rate"),
           ("memory", "memory_size", "Replay memory size"), ("batch", "batch_size", "Batch size")]


def sync(entity, project):
    runs = sorted((ROOT / "results" / "wandb").glob("offline-run-*"))
    if not runs:
        print("no offline runs found in results/wandb/")
        return
    print(f"syncing {len(runs)} runs to {entity}/{project}")
    cmd = ["wandb", "sync", "--entity", entity, "--project", project] + [str(r) for r in runs]
    subprocess.run(cmd, check=True)


def build_report(entity, project, dry_run=False):
    import wandb_workspaces.reports.v2 as wr

    def runset(name, filters, groupby=None):
        return wr.Runset(entity=entity, project=project, name=name, filters=filters, groupby=groupby or [])

    blocks = [
        wr.H1("CMPS458 Assignment 3: DQN vs DDQN"),
        wr.P("Training curves, 100 test episodes and videos for CartPole-v1, Acrobot-v1 and MountainCar-v0. "
             "DQN vs DDQN uses the baseline with 10 seeds (0 to 9). The hyperparameter runs (DQN, seeds 0 to 4) change "
             "one value at a time from the baseline. The best setup check compares the best setup with the baseline on "
             "seeds 5 to 9. "
             "test/duration uses the best weights found during training and test_final/duration uses the weights at the end."),
        wr.TableOfContents(),
    ]
    for env in ENVS:
        base = f"Config('env_id') == '{env}' and (Config('tag') == 'baseline' or Config('tag') == 'check_baseline')"
        blocks += [
            wr.H2(env),
            wr.H3("DQN vs DDQN (mean and range of 10 seeds)"),
            wr.PanelGrid(
                runsets=[runset(f"{env} baseline", base, ["config.algo"])],
                panels=[
                    wr.LinePlot(title="Evaluation return (greedy policy)", x="Step", y=["eval/mean_return"],
                                groupby_aggfunc="mean", groupby_rangefunc="minmax"),
                    wr.LinePlot(title="Training episode return", x="Step", y=["train/episode_return"],
                                smoothing_factor=0.8),
                    wr.LinePlot(title="Training loss", x="Step", y=["train/loss"], smoothing_factor=0.8),
                    wr.LinePlot(title="Mean Q value of the replay batch", x="Step", y=["train/mean_q"],
                                smoothing_factor=0.8),
                    wr.LinePlot(title="Epsilon", x="Step", y=["train/epsilon"]),
                    wr.LinePlot(title="Test episode duration, best weights", x="test/episode",
                                y=["test/duration"]),
                    wr.LinePlot(title="Test episode duration, final weights", x="test/episode",
                                y=["test_final/duration"]),
                    wr.BarPlot(title="Mean test duration (best weights)", metrics=["test_mean_duration"]),
                    wr.BarPlot(title="Mean test duration (final weights)", metrics=["final_test_mean_duration"]),
                    wr.BarPlot(title="Training time without evaluation (s)", metrics=["train_time_s"]),
                ],
            ),
            wr.H3("Hyperparameters (DQN, one value changed at a time)"),
        ]
        for tag, param, label in HPARAMS:
            flt = (f"Config('env_id') == '{env}' and Config('algo') == 'dqn' and "
                   f"(Config('tag') == 'baseline' or Config('tag') == '{tag}')")
            blocks.append(wr.PanelGrid(
                runsets=[runset(f"{env} {label}", flt, [f"config.{param}"])],
                panels=[
                    wr.LinePlot(title=f"{label}: evaluation return", x="Step", y=["eval/mean_return"],
                                groupby_aggfunc="mean", groupby_rangefunc="minmax"),
                    wr.BarPlot(title=f"{label}: mean test duration (best weights)", metrics=["test_mean_duration"]),
                    wr.BarPlot(title=f"{label}: mean test duration (final weights)",
                               metrics=["final_test_mean_duration"]),
                ],
            ))
        best = (f"Config('env_id') == '{env}' and (Config('tag') == 'best' or Config('tag') == 'check_baseline')")
        blocks += [
            wr.H3("Best setup against the baseline on seeds 5 to 9"),
            wr.PanelGrid(
                runsets=[runset(f"{env} best", best, ["config.tag", "config.algo"])],
                panels=[
                    wr.LinePlot(title="Evaluation return", x="Step", y=["eval/mean_return"],
                                groupby_aggfunc="mean", groupby_rangefunc="minmax"),
                    wr.BarPlot(title="Mean test duration (best weights)", metrics=["test_mean_duration"]),
                    wr.BarPlot(title="Mean test duration (final weights)", metrics=["final_test_mean_duration"]),
                ],
            ),
        ]
        blocks += [
            wr.H3("Trained agent"),
            wr.PanelGrid(runsets=[runset(f"{env} videos", f"Config('env_id') == '{env}' and Config('record_video') == True")],
                         panels=[wr.MediaBrowser(media_keys=["video"])]),
        ]

    report = wr.Report(project=project, entity=entity, title="CMPS458 A3: DQN and DDQN on classic control",
                       description="Experiment charts for assignment 3", blocks=blocks, width="fluid")
    if dry_run:
        # offline check: fake the one server call that looks up the project id
        import wandb_workspaces.reports.v2.interface as iface

        iface._get_api = lambda: None
        iface.execute_graphql = lambda *args, **kwargs: {"project": {"internalId": "offline"}}
        report._to_model()
        print(f"report with {len(blocks)} blocks builds fine (not saved)")
        return None
    report.save()
    print("report link:", report.url)
    return report.url


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entity", help="wandb user or team of the runs, default is your default entity")
    p.add_argument("--project", default="cmps458-a3")
    p.add_argument("--skip-sync", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="only build the report locally to check it, do not save")
    a = p.parse_args()
    if a.dry_run:
        build_report(a.entity or "offline", a.project, dry_run=True)
        return
    import wandb

    api = wandb.Api()
    entity = a.entity or api.default_entity
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        app_url = wandb.util.app_url(api.settings["base_url"]).rstrip("/")  # wandb.ai or your server, for example Forge
    print(f"entity: {entity}  server: {app_url}")
    if not a.skip_sync:
        sync(entity, a.project)
    print(f"project page (all charts): {app_url}/{entity}/{a.project}")
    build_report(entity, a.project)


if __name__ == "__main__":
    sys.exit(main())
