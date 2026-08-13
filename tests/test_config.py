import unittest

from linkedin_sandbox.config import DEFAULT_ACTIONS, SandboxConfig


class ConfigTests(unittest.TestCase):
    def test_config_filters_unknown_actions(self):
        config = SandboxConfig.from_mapping({"actions": ["post", "bad-action"]})

        self.assertEqual(config.actions, ("post",))

    def test_config_falls_back_when_all_actions_are_invalid(self):
        config = SandboxConfig.from_mapping({"actions": ["bad-action"]})

        self.assertEqual(config.actions, DEFAULT_ACTIONS)


if __name__ == "__main__":
    unittest.main()
