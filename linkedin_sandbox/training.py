"""Small training loop for validating the sandbox before model RL."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from linkedin_sandbox.env import LinkedInEnv

OPENINGS = (
    "The hard part of {topic} is not the tool choice.",
    "Most teams get {topic} wrong for one simple reason.",
    "A useful lesson I learned about {topic}:",
    "The best signal in {topic} is usually easy to miss.",
)

BODIES = (
    "Start with one audience, one painful workflow, and one measurable behavior change.",
    "The work improves when you measure saves, qualified replies, and follow-up questions instead of applause.",
    "A small feedback loop beats a large vague strategy because it tells you what people actually use.",
    "The practical move is to ship a small test, inspect the response, and keep only what creates action.",
)

CLOSERS = (
    "What signal would you trust before scaling it?",
    "That is the part I would optimize first.",
    "Small honest loops usually beat big polished launches.",
    "The goal is not reach. The goal is useful behavior change.",
)


@dataclass
class BanditPolicy:
    opening_scores: list[float] = field(default_factory=lambda: [0.0 for _ in OPENINGS])
    body_scores: list[float] = field(default_factory=lambda: [0.0 for _ in BODIES])
    closer_scores: list[float] = field(default_factory=lambda: [0.0 for _ in CLOSERS])
    opening_counts: list[int] = field(default_factory=lambda: [0 for _ in OPENINGS])
    body_counts: list[int] = field(default_factory=lambda: [0 for _ in BODIES])
    closer_counts: list[int] = field(default_factory=lambda: [0 for _ in CLOSERS])

    def choose(self, rng: random.Random, epsilon: float) -> tuple[int, int, int]:
        return (
            self._choose_index(self.opening_scores, self.opening_counts, rng, epsilon),
            self._choose_index(self.body_scores, self.body_counts, rng, epsilon),
            self._choose_index(self.closer_scores, self.closer_counts, rng, epsilon),
        )

    def update(self, indices: tuple[int, int, int], reward: float) -> None:
        for scores, counts, index in (
            (self.opening_scores, self.opening_counts, indices[0]),
            (self.body_scores, self.body_counts, indices[1]),
            (self.closer_scores, self.closer_counts, indices[2]),
        ):
            counts[index] += 1
            scores[index] += (reward - scores[index]) / counts[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "openings": [{"template": template, "score": self.opening_scores[index], "count": self.opening_counts[index]} for index, template in enumerate(OPENINGS)],
            "bodies": [{"template": template, "score": self.body_scores[index], "count": self.body_counts[index]} for index, template in enumerate(BODIES)],
            "closers": [{"template": template, "score": self.closer_scores[index], "count": self.closer_counts[index]} for index, template in enumerate(CLOSERS)],
        }

    @staticmethod
    def _choose_index(scores: list[float], counts: list[int], rng: random.Random, epsilon: float) -> int:
        if rng.random() < epsilon or any(count == 0 for count in counts):
            return rng.randrange(len(scores))
        return max(range(len(scores)), key=lambda index: scores[index])


class BanditTemplateAgent:
    def __init__(self, policy: BanditPolicy | None = None, seed: int | None = None, epsilon: float = 0.1) -> None:
        self.policy = policy or BanditPolicy()
        self.rng = random.Random(seed)
        self.epsilon = epsilon
        self.last_indices = (0, 0, 0)

    def act(self, observation: dict[str, str]) -> str:
        topic = _topic_from_instruction(observation.get("instruction", "LinkedIn content"))
        self.last_indices = self.policy.choose(self.rng, self.epsilon)
        opening = OPENINGS[self.last_indices[0]].format(topic=topic)
        body = BODIES[self.last_indices[1]]
        closer = CLOSERS[self.last_indices[2]]
        return (
            f"{opening}\n\n"
            f"{body}\n\n"
            "A practical loop:\n"
            "1. Write one clear idea.\n"
            "2. Watch what the right audience saves or questions.\n"
            "3. Improve the next draft from that evidence.\n\n"
            f"{closer}"
        )

    def learn(self, reward: float) -> None:
        self.policy.update(self.last_indices, reward)


def train_bandit_policy(
    *,
    episodes: int = 25,
    max_steps: int = 4,
    seed: int = 42,
    epsilon: float = 0.2,
    output_path: Path | None = None,
) -> dict[str, Any]:
    rng = random.Random(seed)
    policy = BanditPolicy()
    agent = BanditTemplateAgent(policy=policy, seed=seed, epsilon=epsilon)
    episode_rewards: list[float] = []

    for _ in range(episodes):
        env = LinkedInEnv(max_steps=max_steps, seed=rng.randrange(1_000_000))
        observation, _ = env.reset(options={"action_type": "post"})
        rewards: list[float] = []
        done = False

        while not done:
            action = agent.act(observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            agent.learn(reward)
            rewards.append(reward)
            done = terminated or truncated

        episode_rewards.append(sum(rewards))

    result = {
        "episodes": episodes,
        "max_steps": max_steps,
        "seed": seed,
        "epsilon": epsilon,
        "average_episode_reward": round(mean(episode_rewards), 4) if episode_rewards else 0.0,
        "best_episode_reward": round(max(episode_rewards), 4) if episode_rewards else 0.0,
        "policy": policy.to_dict(),
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _topic_from_instruction(instruction: str) -> str:
    lowered = instruction.lower()
    if "about " in lowered:
        return instruction[lowered.index("about ") + len("about ") :].split(" for ")[0].split(".")[0].strip()
    return "LinkedIn content"
