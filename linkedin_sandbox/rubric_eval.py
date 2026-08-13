"""Evaluate the scoring rubric against labeled content examples."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from linkedin_sandbox.config import load_config
from linkedin_sandbox.rewards import RewardScorer
from linkedin_sandbox.simulator import ActionType, FeedSimulator

DEFAULT_RUBRIC_EXAMPLES_PATH = Path(__file__).resolve().parent / "data" / "rubric_examples.json"


@dataclass(frozen=True)
class RubricExampleResult:
    example_id: str
    label: str
    reward: float
    expected_min: float
    expected_max: float
    passed: bool
    weakest_component: str
    strongest_component: str
    warnings: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "label": self.label,
            "reward": self.reward,
            "expected_min": self.expected_min,
            "expected_max": self.expected_max,
            "passed": self.passed,
            "weakest_component": self.weakest_component,
            "strongest_component": self.strongest_component,
            "warnings": list(self.warnings),
        }


def evaluate_labeled_examples(path: Path | None = None) -> dict[str, Any]:
    examples = load_labeled_examples(path or DEFAULT_RUBRIC_EXAMPLES_PATH)
    config = load_config()
    scorer = RewardScorer(weights=config.reward_weights)
    results: list[RubricExampleResult] = []

    for example in examples:
        seed = int(example.get("seed", config.seed))
        action_type = _action_type(example.get("action_type", "post"))
        scenario = FeedSimulator(seed=seed).make_scenario(action_type=action_type)
        content = str(example.get("content", ""))
        engagement_seed = _engagement_seed(seed, action_type, scenario.topic, content)
        engagement = FeedSimulator(seed=engagement_seed).estimate_engagement(content, scenario)
        breakdown = scorer.score(content, scenario, engagement)
        diagnostics = scorer.explain(content, scenario, engagement, breakdown)
        components = {key: value for key, value in breakdown.as_dict().items() if key != "total"}
        expected_min = float(example.get("expected_min", 0.0))
        expected_max = float(example.get("expected_max", 999.0))
        results.append(
            RubricExampleResult(
                example_id=str(example.get("id", "")),
                label=str(example.get("label", "")),
                reward=breakdown.total,
                expected_min=expected_min,
                expected_max=expected_max,
                passed=expected_min <= breakdown.total <= expected_max,
                weakest_component=min(components, key=components.get),
                strongest_component=max(components, key=components.get),
                warnings=tuple(diagnostics["warnings"]),
            )
        )

    return {
        "examples": len(results),
        "pass_rate": round(sum(result.passed for result in results) / len(results), 4) if results else 0.0,
        "average_reward": round(mean(result.reward for result in results), 4) if results else 0.0,
        "results": [result.as_dict() for result in results],
    }


def load_labeled_examples(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    examples = payload.get("examples", []) if isinstance(payload, dict) else []
    if not isinstance(examples, list):
        raise ValueError("Rubric examples file must contain an examples list.")
    return [example for example in examples if isinstance(example, dict)]


def _action_type(value: object) -> ActionType:
    if value in ("post", "comment", "reply"):
        return value  # type: ignore[return-value]
    raise ValueError("Rubric example action_type must be post, comment, or reply.")


def _engagement_seed(seed: int, action_type: str, topic: str, content: str) -> int:
    digest = hashlib.sha256(f"{seed}:{action_type}:{topic}:{content}".encode()).hexdigest()
    return int(digest[:12], 16)
