"""Command line interface for the LinkedIn sandbox."""

from __future__ import annotations

import argparse
import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import Any

from linkedin_sandbox.agents import RandomAgent, TemplateAgent
from linkedin_sandbox.config import load_config
from linkedin_sandbox.env import LinkedInEnv
from linkedin_sandbox.evaluation import evaluate_agent
from linkedin_sandbox.rewards import RewardScorer
from linkedin_sandbox.rubric_eval import DEFAULT_RUBRIC_EXAMPLES_PATH, evaluate_labeled_examples
from linkedin_sandbox.training import BanditTemplateAgent, train_bandit_policy

CONFIG = load_config()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="linkedin-sandbox")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser("demo", help="Run a demo episode with a baseline agent.")
    demo_parser.add_argument("--agent", choices=["template", "random"], default="template")
    demo_parser.add_argument("--steps", type=int, default=CONFIG.max_steps)
    demo_parser.add_argument("--seed", type=int, default=CONFIG.seed)
    demo_parser.add_argument("--json", action="store_true", help="Print machine-readable episode output.")

    inspect_parser = subparsers.add_parser("inspect", help="Show generated scenarios, agent output, rewards, and engagement.")
    inspect_parser.add_argument("--agent", choices=["template", "random", "bandit"], default="template")
    inspect_parser.add_argument("--count", type=int, default=3)
    inspect_parser.add_argument("--seed", type=int, default=CONFIG.seed)
    inspect_parser.add_argument("--json", action="store_true", help="Print machine-readable inspection output.")

    score_parser = subparsers.add_parser("score", help="Score a piece of LinkedIn content from a text file.")
    score_parser.add_argument("path", type=Path)
    score_parser.add_argument("--seed", type=int, default=CONFIG.seed)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate an agent over many simulated episodes.")
    eval_parser.add_argument("--agent", choices=["template", "random", "bandit"], default="template")
    eval_parser.add_argument("--episodes", type=int, default=10)
    eval_parser.add_argument("--steps", type=int, default=CONFIG.max_steps)
    eval_parser.add_argument("--seed", type=int, default=CONFIG.seed)

    train_parser = subparsers.add_parser("train", help="Train a small template bandit policy.")
    train_parser.add_argument("--episodes", type=int, default=25)
    train_parser.add_argument("--steps", type=int, default=CONFIG.max_steps)
    train_parser.add_argument("--seed", type=int, default=CONFIG.seed)
    train_parser.add_argument("--epsilon", type=float, default=0.2)
    train_parser.add_argument("--output", type=Path, default=Path("runs/bandit_policy.json"))

    rubric_parser = subparsers.add_parser("rubric-eval", help="Evaluate the scorer against labeled rubric examples.")
    rubric_parser.add_argument("--path", type=Path, default=DEFAULT_RUBRIC_EXAMPLES_PATH)

    run_all_parser = subparsers.add_parser("run-all", help="Run inspect, demo, evaluate, and train in one command.")
    run_all_parser.add_argument("--agent", choices=["template", "random", "bandit"], default="template")
    run_all_parser.add_argument("--seed", type=int, default=CONFIG.seed)
    run_all_parser.add_argument("--steps", type=int, default=3)
    run_all_parser.add_argument("--episodes", type=int, default=5)
    run_all_parser.add_argument("--train-episodes", type=int, default=10)
    run_all_parser.add_argument("--output", type=Path, default=Path("runs/bandit_policy.json"))
    run_all_parser.add_argument("--skip-tests", action="store_true", help="Skip the final unit-test check.")

    args = parser.parse_args(argv)
    if args.command == "demo":
        return run_demo(args)
    if args.command == "inspect":
        return run_inspect(args)
    if args.command == "score":
        return run_score(args)
    if args.command == "evaluate":
        return run_evaluate(args)
    if args.command == "train":
        return run_train(args)
    if args.command == "rubric-eval":
        return run_rubric_eval(args)
    if args.command == "run-all":
        return run_run_all(args)
    return 1


def run_demo(args: argparse.Namespace) -> int:
    agent = TemplateAgent() if args.agent == "template" else RandomAgent(seed=args.seed)
    env = LinkedInEnv(max_steps=args.steps, seed=args.seed)
    observation, _ = env.reset()
    episode: list[dict[str, Any]] = []

    done = False
    while not done:
        action = agent.act(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        episode.append(
            {
                "action": action,
                "reward": reward,
                "reward_breakdown": info["reward_breakdown"],
                "engagement": info["engagement"],
            }
        )
        done = terminated or truncated

    if args.json:
        print(json.dumps(episode, indent=2))
    else:
        for index, item in enumerate(episode, start=1):
            print(f"\n--- Step {index} ---")
            print(item["action"])
            print(f"Reward: {item['reward']}")
            print(f"Breakdown: {item['reward_breakdown']}")
            print(f"Engagement: {item['engagement']}")
    return 0


def run_inspect(args: argparse.Namespace) -> int:
    records = inspect_scenarios(
        agent_name=args.agent,
        count=args.count,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(records, indent=2))
    else:
        _print_inspection(records)
    return 0


def run_score(args: argparse.Namespace) -> int:
    text = args.path.read_text(encoding="utf-8")
    env = LinkedInEnv(max_steps=1, seed=args.seed)
    _, info = env.reset(options={"action_type": "post"})
    engagement = env.simulator.estimate_engagement(text, info["scenario"])
    breakdown = RewardScorer(weights=CONFIG.reward_weights).score(text, info["scenario"], engagement)
    print(json.dumps({"reward": breakdown.total, "breakdown": breakdown.as_dict(), "engagement": engagement}, indent=2))
    return 0


def run_evaluate(args: argparse.Namespace) -> int:
    agent = _make_agent(args.agent, args.seed)
    result = evaluate_agent(
        agent,
        episodes=args.episodes,
        max_steps=args.steps,
        seed=args.seed,
        baseline=RandomAgent(seed=args.seed),
    )
    print(json.dumps(result.as_dict(), indent=2))
    return 0


def run_train(args: argparse.Namespace) -> int:
    result = train_bandit_policy(
        episodes=args.episodes,
        max_steps=args.steps,
        seed=args.seed,
        epsilon=args.epsilon,
        output_path=args.output,
    )
    print(json.dumps(result, indent=2))
    return 0


def run_rubric_eval(args: argparse.Namespace) -> int:
    result = evaluate_labeled_examples(path=args.path)
    print(json.dumps(result, indent=2))
    return 0 if result["pass_rate"] == 1.0 else 1


def run_run_all(args: argparse.Namespace) -> int:
    print("\n=== Inspect Scenarios ===")
    inspection = inspect_scenarios(agent_name=args.agent, count=2, seed=args.seed)
    _print_inspection(inspection)

    print("\n=== Demo Episode ===")
    run_demo(
        argparse.Namespace(
            agent=args.agent if args.agent in ("template", "random") else "template",
            steps=args.steps,
            seed=args.seed,
            json=False,
        )
    )

    print("\n=== Evaluation ===")
    run_evaluate(
        argparse.Namespace(
            agent=args.agent,
            episodes=args.episodes,
            steps=args.steps,
            seed=args.seed,
        )
    )

    print("\n=== Training ===")
    run_train(
        argparse.Namespace(
            episodes=args.train_episodes,
            steps=args.steps,
            seed=args.seed,
            epsilon=0.2,
            output=args.output,
        )
    )

    print("\n=== Rubric Evaluation ===")
    rubric_status = run_rubric_eval(argparse.Namespace(path=DEFAULT_RUBRIC_EXAMPLES_PATH))
    if rubric_status != 0:
        return rubric_status

    if not args.skip_tests:
        print("\n=== Tests ===")
        return run_tests()
    return 0


def _make_agent(name: str, seed: int):
    if name == "random":
        return RandomAgent(seed=seed)
    if name == "bandit":
        return BanditTemplateAgent(seed=seed, epsilon=0.0)
    return TemplateAgent()


def run_tests() -> int:
    suite = unittest.defaultTestLoader.discover("tests")
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def inspect_scenarios(agent_name: str, count: int, seed: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index in range(count):
        env = LinkedInEnv(max_steps=1, seed=seed + index)
        agent = _make_agent(agent_name, seed + index)
        observation, info = env.reset()
        scenario = info["scenario"]
        action = agent.act(observation)
        _, reward, terminated, truncated, step_info = env.step(action)
        records.append(
            {
                "scenario_number": index + 1,
                "scenario": _scenario_to_dict(scenario),
                "observation": observation,
                "agent_output": action,
                "reward": reward,
                "reward_breakdown": step_info["reward_breakdown"],
                "engagement": step_info["engagement"],
                "terminated": terminated,
                "truncated": truncated,
            }
        )
    return records


def _scenario_to_dict(scenario: Any) -> dict[str, Any]:
    return {
        "action_type": scenario.action_type,
        "topic": scenario.topic,
        "instruction": scenario.instruction,
        "persona": asdict(scenario.persona),
        "feed": [asdict(post) for post in scenario.feed],
    }


def _print_inspection(records: list[dict[str, Any]]) -> None:
    for record in records:
        scenario = record["scenario"]
        persona = scenario["persona"]
        print(f"\n--- Scenario {record['scenario_number']} ---")
        print(f"Action type: {scenario['action_type']}")
        print(f"Topic: {scenario['topic']}")
        print(f"Persona: {persona['name']} ({persona['role']})")
        print(f"Audience: {persona['audience']}")
        print(f"Instruction: {scenario['instruction']}")
        print("Feed:")
        for post in scenario["feed"]:
            print(f"- {post['author']} ({post['role']}): {post['text']} [engagement={post['engagement_rate']}]")
        print("\nAgent output:")
        print(record["agent_output"])
        print(f"\nReward: {record['reward']}")
        print(f"Reward breakdown: {record['reward_breakdown']}")
        print(f"Engagement: {record['engagement']}")


if __name__ == "__main__":
    raise SystemExit(main())
