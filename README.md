# DQN and DDQN on classic control

CMPS458 Reinforcement Learning, Assignment 3

All experiment charts, test durations and videos: [WandB report](https://forge.coreweave.com/wandb/abdelrahman-emad46-learn-cairo-university/cmps458-a3/reports/CMPS458-A3-DQN-and-DDQN-on-classic-control--VmlldzoxODM3NzY1MA?accessToken=4a0vc95y3vml04ryxsfztt4nv1cz9vgosgzhqcrxwpruh8wcq9px5w5pckk4f7nu)

Report: [report/Assignment3_Report.pdf](report/Assignment3_Report.pdf)

DQN and Double DQN written with PyTorch, trained on CartPole-v1, Acrobot-v1 and MountainCar-v0, tested for 100 episodes per environment, with a one-at-a-time hyperparameter study. All runs are logged to Weights & Biases.

The report with the results and the answers is `report/Assignment3_Report.pdf`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # the CPU build of torch is enough, the networks are small
wandb login            # paste your API key (wandb.ai/authorize, or the authorize page of your WandB server)
```

## Run

```bash
python -m pytest                                        # unit tests
python scripts/train.py --env CartPole-v1 --algo ddqn --video   # one run
python scripts/run_experiments.py --workers 18          # baselines + sweep, 195 runs (finished runs are skipped)
python scripts/analyze.py                               # tables, figures and results/best_setup.json
python scripts/run_experiments.py --workers 18 --only best   # best setup and baseline again on new seeds 5 to 9
python scripts/analyze.py
python scripts/benchmark_update.py                      # time of one DQN and one DDQN update
python scripts/overestimation.py                        # Q(s, a) against the real return (needs the baseline .pt weights)
python scripts/overestimation.py --plot-only            # only redraw its figure from results/overestimation.json
python scripts/make_tables.py                           # all LaTeX tables of the report from the results
python scripts/wandb_report.py --entity YOUR_USERNAME --skip-sync   # build the WandB report
```

Without internet set `WANDB_MODE=offline`, then later run `python scripts/wandb_report.py --entity YOUR_USERNAME` to upload the offline runs and build the report.

## Files

```
dqn/agent.py               Q network, replay memory, DQN / DDQN agent
dqn/config.py              default hyperparameters for every environment
dqn/train.py               training loop, 100 test episodes, RecordVideo, WandB logging
scripts/train.py           train one agent from the command line
scripts/run_experiments.py baselines (DQN and DDQN) + hyperparameter sweep (DQN) + best setup, 5 seeds each
scripts/analyze.py         summary tables and figures
scripts/wandb_report.py    build the WandB report (and upload offline runs if needed)
scripts/benchmark_update.py time of one gradient update of DQN and DDQN
scripts/overestimation.py  compare the learned Q values with the real returns
scripts/make_tables.py     write the report tables from results/summary.json
tests/                     unit tests
videos/                    one recorded test episode per environment and algorithm
results/runs/              results of every run (json)
```
