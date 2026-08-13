import tempfile
import unittest
from pathlib import Path

from linkedin_sandbox import RandomAgent, TemplateAgent, evaluate_agent, evaluate_labeled_examples, train_bandit_policy


class EvaluationTrainingTests(unittest.TestCase):
    def test_evaluate_agent_runs_multiple_episodes(self):
        result = evaluate_agent(TemplateAgent(), episodes=2, max_steps=2, seed=5, baseline=RandomAgent(seed=5))

        self.assertEqual(result.episodes, 2)
        self.assertGreater(result.average_total_reward, 0.0)
        self.assertIsNotNone(result.win_rate_against)

    def test_train_bandit_policy_writes_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "policy.json"
            result = train_bandit_policy(episodes=3, max_steps=2, seed=9, output_path=output)

            self.assertTrue(output.exists())
            self.assertIn("policy", result)
            self.assertGreater(result["average_episode_reward"], 0.0)

    def test_labeled_rubric_examples_pass(self):
        result = evaluate_labeled_examples()

        self.assertEqual(result["pass_rate"], 1.0)
        self.assertEqual(result["examples"], 5)


if __name__ == "__main__":
    unittest.main()
