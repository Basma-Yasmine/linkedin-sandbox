"""Tiny fallback space classes with a Gymnasium-like surface.

The project can use real gymnasium spaces when installed. These fallback
classes keep demos and tests runnable in a fresh Python environment.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


class Discrete:
    def __init__(self, n: int) -> None:
        if n <= 0:
            raise ValueError("Discrete space requires n > 0")
        self.n = n

    def sample(self) -> int:
        return random.randrange(self.n)

    def contains(self, value: Any) -> bool:
        return isinstance(value, int) and 0 <= value < self.n


@dataclass(frozen=True)
class Text:
    max_length: int = 3000

    def sample(self) -> str:
        return ""

    def contains(self, value: Any) -> bool:
        return isinstance(value, str) and len(value) <= self.max_length


class Dict:
    def __init__(self, spaces: dict[str, Any]) -> None:
        self.spaces = spaces

    def sample(self) -> dict[str, Any]:
        return {key: space.sample() for key, space in self.spaces.items()}

    def contains(self, value: Any) -> bool:
        if not isinstance(value, dict):
            return False
        return all(key in value and space.contains(value[key]) for key, space in self.spaces.items())


def load_spaces():
    try:
        from gymnasium import spaces as gym_spaces

        return gym_spaces
    except ImportError:
        return type("FallbackSpaces", (), {"Discrete": Discrete, "Text": Text, "Dict": Dict})


def load_env_base():
    try:
        import gymnasium as gym

        return gym.Env
    except ImportError:
        return object
