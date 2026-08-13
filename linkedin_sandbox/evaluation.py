"""Evaluation helpers for comparing sandbox agents."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any

from linkedin_sandbox.agents import Agent
from linkedin_sandbox.env import LinkedInEnv


@dataclass(frozen=True)
class EpisodeResult:
    total_reward: float
    average_reward: float
    steps: int
    records: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_reward": self.total_reward,
            "average_reward": self.average_reward,
            "steps": self.steps,
            "records": list(self.records),
        }


@dataclass(frozen=True)
class EvaluationResult:
    episodes: int
    average_total_reward: float
    average_step_reward: float
    win_rate_against: float | None
    episode_results: tuple[EpisodeResult, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "episodes": self.episodes,
            "average_total_reward": self.average_total_reward,
            "average_step_reward": self.average_step_reward,
            "win_rate_against": self.win_rate_against,
            "episode_results": [episode.as_dict() for episode in self.episode_results],
        }


def run_episode(agent: Agent, *, max_steps: int = 4, seed: int | None = None) -> EpisodeResult:
    env = LinkedInEnv(max_steps=max_steps, seed=seed)
    observation, _ = env.reset()
    records: list[dict[str, Any]] = []
    done = False

    while not done:
        action = agent.act(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        records.append(
            {
                "action": action,
                "reward": reward,
                "reward_breakdown": info["reward_breakdown"],
                "engagement": info["engagement"],
            }
        )
        done = terminated or truncated

    rewards = [record["reward"] for record in records]
    total = round(sum(rewards), 4)
    return EpisodeResult(
        total_reward=total,
        average_reward=round(mean(rewards), 4) if rewards else 0.0,
        steps=len(records),
        records=tuple(records),
    )


def evaluate_agent(
    agent: Agent,
    *,
    episodes: int = 10,
    max_steps: int = 4,
    seed: int = 42,
    baseline: Agent | None = None,
) -> EvaluationResult:
    episode_results = tuple(
        run_episode(agent, max_steps=max_steps, seed=seed + index)
        for index in range(episodes)
    )
    totals = [episode.total_reward for episode in episode_results]
    step_rewards = [record["reward"] for episode in episode_results for record in episode.records]

    win_rate = None
    if baseline is not None:
        baseline_results = tuple(
            run_episode(baseline, max_steps=max_steps, seed=seed + index)
            for index in range(episodes)
        )
        wins = sum(
            agent_result.total_reward > baseline_result.total_reward
            for agent_result, baseline_result in zip(episode_results, baseline_results, strict=True)
        )
        win_rate = round(wins / episodes, 4) if episodes else 0.0

    return EvaluationResult(
        episodes=episodes,
        average_total_reward=round(mean(totals), 4) if totals else 0.0,
        average_step_reward=round(mean(step_rewards), 4) if step_rewards else 0.0,
        win_rate_against=win_rate,
        episode_results=episode_results,
    )
