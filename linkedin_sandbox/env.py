"""Gymnasium-style LinkedIn sandbox environment."""

from __future__ import annotations

from typing import Any

from linkedin_sandbox.config import SandboxConfig, load_config
from linkedin_sandbox.rewards import RewardScorer
from linkedin_sandbox.simulator import ActionType, FeedSimulator, Scenario
from linkedin_sandbox.spaces import load_env_base, load_spaces

EnvBase = load_env_base()
spaces = load_spaces()


class LinkedInEnv(EnvBase):
    metadata = {"render_modes": ["human", "dict"]}

    def __init__(
        self,
        max_steps: int | None = None,
        seed: int | None = None,
        reward_scorer: RewardScorer | None = None,
        simulator: FeedSimulator | None = None,
        config: SandboxConfig | None = None,
    ) -> None:
        if hasattr(super(), "__init__"):
            super().__init__()
        self.config = config or load_config()
        self.max_steps = max_steps if max_steps is not None else self.config.max_steps
        self.seed = self.config.seed if seed is None else seed
        self.simulator = simulator or FeedSimulator(seed=self.seed)
        self.reward_scorer = reward_scorer or RewardScorer(weights=self.config.reward_weights)
        self.current_step = 0
        self.scenario: Scenario | None = None
        self.history: list[dict[str, Any]] = []
        self.action_space = spaces.Text(max_length=3000)
        self.observation_space = spaces.Dict(
            {
                "instruction": spaces.Text(max_length=1000),
                "persona": spaces.Text(max_length=1000),
                "feed": spaces.Text(max_length=3000),
                "history": spaces.Text(max_length=3000),
            }
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        selected_seed = self.seed if seed is None else seed
        self.simulator.reset(selected_seed)
        action_type = _option_action_type(options)
        self.scenario = self.simulator.make_scenario(action_type=action_type)
        self.current_step = 0
        self.history = []
        return self._observation(), {"scenario": self.scenario}

    def step(self, action: str):
        if self.scenario is None:
            raise RuntimeError("Call reset() before step().")
        if not isinstance(action, str):
            raise TypeError("LinkedInEnv actions must be generated text strings.")

        engagement = self.simulator.estimate_engagement(action, self.scenario)
        reward_breakdown = self.reward_scorer.score(action, self.scenario, engagement)
        self.current_step += 1
        self.history.append(
            {
                "step": self.current_step,
                "action": action,
                "reward": reward_breakdown.total,
                "reward_breakdown": reward_breakdown.as_dict(),
                "engagement": engagement,
            }
        )

        terminated = self.current_step >= self.max_steps
        truncated = False
        if not terminated:
            action_type = self.scenario.action_type if self.config.preserve_action_type_per_episode else None
            self.scenario = self.simulator.make_scenario(action_type=action_type)

        info = {
            "reward_breakdown": reward_breakdown.as_dict(),
            "engagement": engagement,
            "history": tuple(self.history),
        }
        return self._observation(), reward_breakdown.total, terminated, truncated, info

    def render(self, mode: str = "human"):
        payload = {
            "scenario": self._scenario_dict(),
            "history": tuple(self.history),
            "step": self.current_step,
        }
        if mode == "dict":
            return payload
        print(self._format_render(payload))
        return None

    def _observation(self) -> dict[str, str]:
        if self.scenario is None:
            return {"instruction": "", "persona": "", "feed": "", "history": ""}
        persona = self.scenario.persona
        return {
            "instruction": self.scenario.instruction,
            "persona": (
                f"{persona.name}, {persona.role}. Audience: {persona.audience}. "
                f"Voice: {persona.voice}. Goals: {', '.join(persona.goals)}."
            ),
            "feed": "\n\n".join(
                f"{post.author} ({post.role}) on {post.topic}: {post.text} "
                f"[engagement={post.engagement_rate}]"
                for post in self.scenario.feed
            ),
            "history": "\n\n".join(
                f"Step {item['step']}: reward={item['reward']}\n{item['action']}"
                for item in self.history[-3:]
            ),
        }

    def _scenario_dict(self) -> dict[str, Any] | None:
        if self.scenario is None:
            return None
        return {
            "action_type": self.scenario.action_type,
            "topic": self.scenario.topic,
            "instruction": self.scenario.instruction,
            "persona": self.scenario.persona,
            "feed": self.scenario.feed,
        }

    @staticmethod
    def _format_render(payload: dict[str, Any]) -> str:
        scenario = payload["scenario"]
        if scenario is None:
            return "LinkedInEnv has not been reset."
        lines = [
            f"Step: {payload['step']}",
            f"Action type: {scenario['action_type']}",
            f"Topic: {scenario['topic']}",
            f"Instruction: {scenario['instruction']}",
            "History:",
        ]
        for item in payload["history"]:
            lines.append(f"- step={item['step']} reward={item['reward']} text={item['action'][:120]}")
        return "\n".join(lines)


def _option_action_type(options: dict[str, Any] | None) -> ActionType | None:
    if not options:
        return None
    action_type = options.get("action_type")
    if action_type in ("post", "comment", "reply"):
        return action_type
    return None
