"""Runtime configuration for the LinkedIn sandbox."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.json"

DEFAULT_ACTIONS = ("post", "comment", "reply")
DEFAULT_REWARD_WEIGHTS = {
    "hook": 0.2,
    "tone": 0.5,
    "structure": 0.3,
    "engagement": 1.0,
    "clarity": 0.3,
    "authenticity": 0.4,
    "relevance": 0.6,
    "safety": 1.0,
    "length": 0.2,
}


@dataclass(frozen=True)
class SandboxConfig:
    max_steps: int = 4
    seed: int = 42
    actions: tuple[str, ...] = DEFAULT_ACTIONS
    reward_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_REWARD_WEIGHTS))
    max_content_chars: int = 6000
    max_json_body_bytes: int = 65536
    max_scenarios: int = 200
    scenario_ttl_seconds: int = 3600
    history_max_records: int = 250
    history_recent_limit: int = 8
    preserve_action_type_per_episode: bool = True

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> SandboxConfig:
        actions = tuple(
            action for action in _string_tuple(values.get("actions", DEFAULT_ACTIONS), fallback=DEFAULT_ACTIONS)
            if action in DEFAULT_ACTIONS
        ) or DEFAULT_ACTIONS
        weights = dict(DEFAULT_REWARD_WEIGHTS)
        raw_weights = values.get("reward_weights", {})
        if isinstance(raw_weights, Mapping):
            for key, value in raw_weights.items():
                if key in weights:
                    weights[str(key)] = _positive_float(value, weights[str(key)])

        return cls(
            max_steps=_positive_int(values.get("max_steps"), cls.max_steps),
            seed=_int_value(values.get("seed"), cls.seed),
            actions=actions,
            reward_weights=weights,
            max_content_chars=_positive_int(values.get("max_content_chars"), cls.max_content_chars),
            max_json_body_bytes=_positive_int(values.get("max_json_body_bytes"), cls.max_json_body_bytes),
            max_scenarios=_positive_int(values.get("max_scenarios"), cls.max_scenarios),
            scenario_ttl_seconds=_positive_int(values.get("scenario_ttl_seconds"), cls.scenario_ttl_seconds),
            history_max_records=_positive_int(values.get("history_max_records"), cls.history_max_records),
            history_recent_limit=_positive_int(values.get("history_recent_limit"), cls.history_recent_limit),
            preserve_action_type_per_episode=bool(
                values.get("preserve_action_type_per_episode", cls.preserve_action_type_per_episode)
            ),
        )


def load_config(path: Path | None = None) -> SandboxConfig:
    selected_path = path or DEFAULT_CONFIG_PATH
    if not selected_path.exists():
        return SandboxConfig()
    try:
        data = json.loads(selected_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid sandbox config JSON at {selected_path}") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"Sandbox config must be a JSON object: {selected_path}")
    return SandboxConfig.from_mapping(data)


def _string_tuple(value: Any, *, fallback: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        return fallback
    selected = tuple(str(item) for item in value if str(item))
    return selected or fallback


def _positive_int(value: Any, fallback: int) -> int:
    try:
        selected = int(value)
    except (TypeError, ValueError):
        return fallback
    return selected if selected > 0 else fallback


def _int_value(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _positive_float(value: Any, fallback: float) -> float:
    try:
        selected = float(value)
    except (TypeError, ValueError):
        return fallback
    return selected if selected >= 0 else fallback
