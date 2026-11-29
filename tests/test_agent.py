"""Tests for the DQN / DDQN agent, replay memory and the train loop."""

import math

import numpy as np
import pytest
import torch

from dqn import Agent, QNetwork, ReplayBuffer, default, train


# replay memory
def test_buffer_stores_and_wraps_around():
    buf = ReplayBuffer(3, obs_dim=2)
    for i in range(5):
        buf.add([i, i], i % 2, float(i), [i + 1, i + 1], terminated=(i == 4))
    assert len(buf) == 3
    # the oldest two (0 and 1) were overwritten by 3 and 4
    assert sorted(buf.rewards.tolist()) == [2.0, 3.0, 4.0]
    assert buf.dones[buf.rewards.tolist().index(4.0)] == 1.0


def test_buffer_sample_shapes_and_types():
    buf = ReplayBuffer(100, obs_dim=4, seed=1)
    for i in range(50):
        buf.add(np.ones(4) * i, i % 2, 1.0, np.ones(4), False)
    obs, act, rew, nxt, done = buf.sample(32)
    assert obs.shape == (32, 4) and nxt.shape == (32, 4)
    assert act.shape == rew.shape == done.shape == (32,)
    assert obs.dtype == torch.float32 and act.dtype == torch.int64


def test_buffer_only_samples_filled_slots():
    buf = ReplayBuffer(1000, obs_dim=1, seed=0)
    for i in range(10):
        buf.add([i], 0, float(i), [i], False)
    _, _, rew, _, _ = buf.sample(500)
    assert rew.max() <= 9 and rew.min() >= 0


# epsilon
def test_epsilon_starts_at_start_and_decays_to_end():
    a = Agent(4, 2, eps_start=1.0, eps_end=0.05, eps_decay=1000)
    assert a.epsilon() == pytest.approx(1.0)
    a.steps = 1000
    assert a.epsilon() == pytest.approx(0.05 + 0.95 * math.exp(-1))
    a.steps = 100_000
    assert a.epsilon() == pytest.approx(0.05, abs=1e-6)


def test_bigger_decay_means_slower_decay():
    fast, slow = Agent(4, 2, eps_decay=1000), Agent(4, 2, eps_decay=10_000)
    fast.steps = slow.steps = 5000
    assert slow.epsilon() > fast.epsilon()


def test_act_explores_with_eps_one_and_is_greedy_with_eps_zero():
    a = Agent(4, 3, eps_start=1.0, eps_end=1.0, seed=0)
    acts = {a.act(np.zeros(4)) for _ in range(300)}
    assert acts == {0, 1, 2}
    g = Agent(4, 3, eps_start=0.0, eps_end=0.0, seed=0)
    greedy = g.greedy(np.zeros(4))
    assert all(g.act(np.zeros(4)) == greedy for _ in range(50))


# targets
def make_fixed_agent(double):
    """Agent whose online and target networks return fixed Q values."""
    a = Agent(1, 2, double=double, gamma=0.9)

    class Fixed(torch.nn.Module):
        def __init__(self, values):
            super().__init__()
            self.values = torch.tensor(values)

        def forward(self, x):
            return self.values.repeat(x.shape[0], 1)

    a.q = Fixed([[1.0, 5.0]])  # online prefers action 1
    a.q_target = Fixed([[3.0, 2.0]])  # target prefers action 0
    return a


def test_dqn_target_uses_max_of_target_network():
    a = make_fixed_agent(double=False)
    y = a.compute_targets(torch.tensor([1.0]), torch.zeros(1, 1), torch.tensor([0.0]))
    assert y.item() == pytest.approx(1.0 + 0.9 * 3.0)


def test_ddqn_target_uses_online_argmax_and_target_value():
    a = make_fixed_agent(double=True)
    y = a.compute_targets(torch.tensor([1.0]), torch.zeros(1, 1), torch.tensor([0.0]))
    # online picks action 1, the target net says Q(s', 1) = 2
    assert y.item() == pytest.approx(1.0 + 0.9 * 2.0)


@pytest.mark.parametrize("double", [False, True])
def test_no_bootstrap_after_terminal(double):
    a = make_fixed_agent(double)
    y = a.compute_targets(torch.tensor([-1.0]), torch.zeros(1, 1), torch.tensor([1.0]))
    assert y.item() == pytest.approx(-1.0)


def test_ddqn_target_never_bigger_than_dqn_target():
    torch.manual_seed(0)
    for _ in range(20):
        a, b = Agent(3, 4, double=False, seed=1), Agent(3, 4, double=True, seed=1)
        b.q_target.load_state_dict(a.q_target.state_dict())
        with torch.no_grad():
            for p in a.q.parameters():
                p.add_(torch.randn_like(p))
        b.q.load_state_dict(a.q.state_dict())
        nxt = torch.randn(64, 3)
        r, d = torch.zeros(64), torch.zeros(64)
        assert torch.all(b.compute_targets(r, nxt, d) <= a.compute_targets(r, nxt, d) + 1e-6)


def test_truncated_episode_is_not_stored_as_terminal():
    # the train loop passes `terminated`, not `terminated or truncated`
    buf = ReplayBuffer(10, 1)
    buf.add([0], 0, 1.0, [1], terminated=False)
    assert buf.dones[0] == 0.0


# learning step
def test_learn_waits_for_learning_starts():
    a = Agent(2, 2, learning_starts=100, batch_size=8)
    for i in range(50):
        a.memory.add([0, 0], 0, 0.0, [0, 0], False)
        a.steps += 1
        assert a.learn() is None


def test_target_network_updates_only_every_n_updates():
    a = Agent(2, 2, learning_starts=1, batch_size=4, target_update=5, lr=0.1, seed=0)
    for i in range(10):
        a.memory.add(np.random.randn(2), i % 2, 1.0, np.random.randn(2), False)
    before = [p.clone() for p in a.q_target.parameters()]
    for _ in range(4):
        a.steps += 1
        a.learn()
    assert all(torch.equal(x, y) for x, y in zip(before, a.q_target.parameters()))
    a.steps += 1
    a.learn()
    assert all(torch.equal(x, y) for x, y in zip(a.q.parameters(), a.q_target.parameters()))


def test_learning_reduces_loss_on_a_fixed_problem():
    # one state, action 0 gives +1 and ends, action 1 gives 0 and ends: Q should go to (1, 0)
    a = Agent(1, 2, learning_starts=1, batch_size=32, lr=1e-2, seed=0)
    for i in range(200):
        act = i % 2
        a.memory.add([0.0], act, 1.0 if act == 0 else 0.0, [0.0], True)
    for _ in range(500):
        a.steps += 1
        a.learn()
    q = a.q(torch.zeros(1, 1)).detach().numpy()[0]
    assert q[0] == pytest.approx(1.0, abs=0.05) and q[1] == pytest.approx(0.0, abs=0.05)
    assert a.greedy([0.0]) == 0


def test_network_output_shape():
    net = QNetwork(6, 3, hidden=32)
    assert net(torch.zeros(5, 6)).shape == (5, 3)


def test_same_seed_same_result(tmp_path):
    cfg = default("CartPole-v1", total_steps=1500, learning_starts=200, eval_every=500, eval_episodes=2, test_episodes=3)
    r1 = train(cfg, use_wandb=False, quiet=True, out_dir=tmp_path)
    r2 = train(cfg, use_wandb=False, quiet=True, out_dir=tmp_path)
    assert r1["test_durations"] == r2["test_durations"]
    assert [e["return"] for e in r1["train_log"]] == [e["return"] for e in r2["train_log"]]


@pytest.mark.parametrize("env_id", ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"])
@pytest.mark.parametrize("algo", ["dqn", "ddqn"])
def test_short_training_runs_and_tests_100_episodes(env_id, algo, tmp_path):
    cfg = default(env_id, algo=algo, total_steps=600, learning_starts=100, eval_every=300, eval_episodes=1)
    r = train(cfg, use_wandb=False, quiet=True, out_dir=tmp_path)
    assert len(r["test_durations"]) == 100
    limit = {"CartPole-v1": 500, "Acrobot-v1": 500, "MountainCar-v0": 200}[env_id]
    assert all(1 <= d <= limit for d in r["test_durations"])


def test_time_limit_is_not_stored_as_terminal_in_training(tmp_path):
    # MountainCar with a weak agent never reaches the flag, every episode ends by the 200 step time limit
    cfg = default("MountainCar-v0", total_steps=600, learning_starts=10_000, eval_every=10_000, test_episodes=1)
    import sys

    tr = sys.modules["dqn.train"]

    seen = {}
    real_agent = tr.Agent

    class Spy(real_agent):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["agent"] = self

    tr.Agent = Spy
    try:
        train(cfg, use_wandb=False, quiet=True, out_dir=tmp_path)
    finally:
        tr.Agent = real_agent
    mem = seen["agent"].memory
    assert len(mem) == 600 and mem.dones[:600].sum() == 0


def test_best_and_final_weights_are_both_tested(tmp_path):
    cfg = default("CartPole-v1", total_steps=1500, learning_starts=200, eval_every=500, eval_episodes=2, test_episodes=5)
    r = train(cfg, use_wandb=False, quiet=True, out_dir=tmp_path)
    assert len(r["test_durations"]) == 5 and len(r["final_test_durations"]) == 5
    assert r["updates"] > 0 and r["train_time_s"] <= r["wall_time_s"]


def test_custom_cli_run_never_uses_the_baseline_tag(monkeypatch):
    import scripts.train as cli

    got = {}
    monkeypatch.setattr(cli, "train", lambda cfg, use_wandb: got.setdefault("cfg", cfg) and {
        "name": cfg.name(), "test_mean_duration": 0, "test_std_duration": 0, "test_mean_return": 0, "train_time_s": 0})
    monkeypatch.setattr("sys.argv", ["train.py", "--env", "Acrobot-v1", "--lr", "5e-4", "--no-wandb"])
    cli.main()
    assert got["cfg"].tag == "custom" and got["cfg"].value == "lr0.0005"


# analysis helpers
def _row(value, best, final, base=False):
    return {"value": value, "is_baseline": base, "test_mean_duration": best, "final_test_mean_duration": final}


def _summary(env, rows):
    return {"sweep": {env: {"memory": rows}}}


def test_pick_best_keeps_baseline_when_values_tie():
    from scripts.analyze import pick_best

    rows = [_row(2000, 300, 200), _row(50000, 499, 395, base=True), _row(200000, 500, 400)]
    assert pick_best(_summary("CartPole-v1", rows))["CartPole-v1"] == {}


def test_pick_best_breaks_a_tie_with_clearly_better_final_weights():
    from scripts.analyze import pick_best

    rows = [_row(50000, 499, 395, base=True), _row(200000, 500, 467)]
    assert pick_best(_summary("CartPole-v1", rows))["CartPole-v1"] == {"memory_size": 200000}


def test_pick_best_shorter_is_better_for_acrobot():
    from scripts.analyze import pick_best

    rows = [_row(2000, 150, 160), _row(50000, 90, 95, base=True), _row(200000, 70, 75)]
    assert pick_best(_summary("Acrobot-v1", rows))["Acrobot-v1"] == {"memory_size": 200000}


def test_steps_to_learn_ignores_one_lucky_evaluation():
    from scripts.analyze import steps_to_learn

    run = {"config": {"env_id": "CartPole-v1"},
           "eval_log": [{"step": 5000, "mean_return": 500}, {"step": 10000, "mean_return": 40},
                        {"step": 15000, "mean_return": 480}, {"step": 20000, "mean_return": 500}]}
    assert steps_to_learn(run) == 15000
    run["eval_log"] = run["eval_log"][:2]
    assert steps_to_learn(run) is None


def test_cli_run_without_changes_is_tagged_manual(monkeypatch):
    import scripts.train as cli

    got = {}
    monkeypatch.setattr(cli, "train", lambda cfg, use_wandb: got.setdefault("cfg", cfg) and {
        "name": cfg.name(), "test_mean_duration": 0, "test_std_duration": 0, "test_mean_return": 0, "train_time_s": 0})
    monkeypatch.setattr("sys.argv", ["train.py", "--env", "CartPole-v1", "--no-wandb"])
    cli.main()
    assert got["cfg"].tag == "manual"
