"""Default settings for every environment. The sweep changes one value at a time from these."""

from dataclasses import asdict, dataclass, replace


@dataclass
class Config:
    env_id: str = "CartPole-v1"
    algo: str = "dqn"  # "dqn" or "ddqn"
    seed: int = 0
    total_steps: int = 60_000  # environment steps for training
    gamma: float = 0.99  # discount factor
    lr: float = 1e-3  # learning rate of the network
    memory_size: int = 50_000  # replay memory size
    batch_size: int = 64
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay: int = 5_000  # epsilon decay time constant in steps (bigger = slower decay)
    target_update: int = 500  # gradient steps between target network copies
    hidden: int = 128
    learning_starts: int = 1_000
    train_freq: int = 1  # train every N environment steps
    gradient_steps: int = 1  # gradient steps each time we train
    eval_every: int = 5_000  # check the greedy policy every N steps and keep the best one
    eval_episodes: int = 10
    test_episodes: int = 100
    record_video: bool = False
    tag: str = "baseline"  # "baseline" or the name of the hyperparameter that was changed
    value: str = ""  # the changed value, used in the run name

    def to_dict(self):
        return asdict(self)

    def name(self):
        tag = self.tag if not self.value else f"{self.tag}={self.value}"
        return f"{self.env_id}-{self.algo}-{tag}-s{self.seed}"


DEFAULTS = {
    "CartPole-v1": Config(env_id="CartPole-v1", total_steps=60_000, eps_decay=5_000, eps_end=0.02),
    "Acrobot-v1": Config(env_id="Acrobot-v1", total_steps=60_000, eps_decay=5_000),
    # MountainCar needs a different setup: the reward is -1 until the car reaches the flag,
    # so it needs slower exploration and fewer but bigger training rounds
    "MountainCar-v0": Config(
        env_id="MountainCar-v0", total_steps=120_000, gamma=0.98, lr=4e-3, batch_size=128,
        memory_size=10_000, hidden=256, eps_end=0.07, eps_decay=10_000,
        train_freq=16, gradient_steps=8, target_update=300,
    ),
}


def default(env_id, **changes):
    return replace(DEFAULTS[env_id], **changes)
