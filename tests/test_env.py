import unittest

from linkedin_sandbox import LinkedInEnv, TemplateAgent


class LinkedInEnvTests(unittest.TestCase):
    def test_reset_returns_observation_and_info(self):
        env = LinkedInEnv(seed=123)
        observation, info = env.reset()

        self.assertIn("instruction", observation)
        self.assertIn("persona", observation)
        self.assertIn("scenario", info)

    def test_step_returns_gymnasium_style_tuple(self):
        env = LinkedInEnv(max_steps=1, seed=123)
        agent = TemplateAgent()
        observation, _ = env.reset()
        action = agent.act(observation)
        next_observation, reward, terminated, truncated, info = env.step(action)

        self.assertIn("instruction", next_observation)
        self.assertIsInstance(reward, float)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertIn("reward_breakdown", info)

    def test_step_requires_reset(self):
        env = LinkedInEnv(seed=123)

        with self.assertRaises(RuntimeError):
            env.step("hello")

    def test_episode_preserves_selected_action_type(self):
        env = LinkedInEnv(max_steps=3, seed=123)
        env.reset(options={"action_type": "reply"})

        env.step("This matches the thread and adds one specific reply about feedback quality.")

        self.assertIsNotNone(env.scenario)
        self.assertEqual(env.scenario.action_type, "reply")


if __name__ == "__main__":
    unittest.main()
