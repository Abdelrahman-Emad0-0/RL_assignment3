"""DQN and Double DQN agent.

DQN target:   y = r + gamma * max_a' Q_target(s', a')
DDQN target:  y = r + gamma * Q_target(s', argmax_a' Q_online(s', a'))
If the episode terminated at s' there is no gamma term.
"""

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Fixed size circular memory, when it is full the oldest transitions are replaced."""

    def __init__(self, capacity, obs_dim, seed=0):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, terminated):
        self.obs[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_obs[self.pos] = next_obs
        # only a real terminal state stops bootstrapping, a time limit cut does not
        self.dones[self.pos] = float(terminated)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx]),
            torch.as_tensor(self.actions[idx]),
            torch.as_tensor(self.rewards[idx]),
            torch.as_tensor(self.next_obs[idx]),
            torch.as_tensor(self.dones[idx]),
        )

    def __len__(self):
        return self.size


class Agent:
    def __init__(
        self,
        obs_dim,
        n_actions,
        double=False,
        gamma=0.99,
        lr=1e-3,
        memory_size=50_000,
        batch_size=64,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=10_000,
        target_update=500,
        hidden=128,
        learning_starts=1_000,
        train_freq=1,
        gradient_steps=1,
        grad_clip=10.0,
        seed=0,
    ):
        self.n_actions = n_actions
        self.double = double
        self.gamma = gamma
        self.batch_size = batch_size
        self.eps_start, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay
        self.target_update = target_update
        self.learning_starts = learning_starts
        self.train_freq = train_freq
        self.gradient_steps = gradient_steps
        self.grad_clip = grad_clip

        torch.manual_seed(seed)
        self.q = QNetwork(obs_dim, n_actions, hidden)
        self.q_target = QNetwork(obs_dim, n_actions, hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.memory = ReplayBuffer(memory_size, obs_dim, seed)
        self.rng = random.Random(seed)
        self.steps = 0
        self.updates = 0
        self.last_q = None  # mean Q(s, a) of the last batch, to compare overestimation of DQN and DDQN

    def epsilon(self):
        # exponential decay by environment steps, eps_decay is the time constant in steps
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(-self.steps / self.eps_decay)

    def greedy(self, obs):
        with torch.no_grad():
            q = self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def act(self, obs):
        eps = self.epsilon()
        self.steps += 1
        if self.rng.random() < eps:
            return self.rng.randrange(self.n_actions)
        return self.greedy(obs)

    def compute_targets(self, rewards, next_obs, dones):
        with torch.no_grad():
            if self.double:
                # online net picks the action, target net gives its value
                best = self.q(next_obs).argmax(dim=1, keepdim=True)
                next_q = self.q_target(next_obs).gather(1, best).squeeze(1)
            else:
                next_q = self.q_target(next_obs).max(dim=1).values
            return rewards + self.gamma * (1.0 - dones) * next_q

    def learn(self):
        """Every train_freq steps do gradient_steps updates. Returns the mean loss or None."""
        if len(self.memory) < max(self.learning_starts, self.batch_size) or self.steps % self.train_freq:
            return None
        losses = [self._update() for _ in range(self.gradient_steps)]
        return float(sum(losses) / len(losses))

    def _update(self):
        obs, actions, rewards, next_obs, dones = self.memory.sample(self.batch_size)
        q = self.q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        self.last_q = float(q.mean().item())
        target = self.compute_targets(rewards, next_obs, dones)
        loss = F.smooth_l1_loss(q, target)  # Huber loss, less sensitive to big errors than MSE
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.grad_clip)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return float(loss.item())
