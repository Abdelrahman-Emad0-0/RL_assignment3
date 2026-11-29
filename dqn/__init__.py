"""DQN and Double DQN for Gymnasium classic control, CMPS458 assignment 3."""

from .agent import Agent, QNetwork, ReplayBuffer
from .config import DEFAULTS, Config, default
from .train import train

__all__ = ["Agent", "QNetwork", "ReplayBuffer", "Config", "DEFAULTS", "default", "train"]
