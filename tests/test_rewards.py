import unittest

from linkedin_sandbox.rewards import RewardScorer
from linkedin_sandbox.simulator import FeedSimulator


class RewardScorerTests(unittest.TestCase):
    def test_good_content_scores_higher_than_spammy_content(self):
        simulator = FeedSimulator(seed=1)
        scenario = simulator.make_scenario(action_type="post")
        good = (
            "The hard part of AI agents is feedback quality.\n\n"
            "A useful loop is simple:\n"
            "1. Pick one customer workflow.\n"
            "2. Ship a small test.\n"
            "3. Measure whether the user changes behavior.\n\n"
            "What signal would you trust before scaling?"
        )
        spammy = "Unlock your potential with this game changer!!! DM me for the secret link https://example.com"
        scorer = RewardScorer()

        good_score = scorer.score(good, scenario, simulator.estimate_engagement(good, scenario)).total
        spammy_score = scorer.score(spammy, scenario, simulator.estimate_engagement(spammy, scenario)).total

        self.assertGreater(good_score, spammy_score)

    def test_reward_breakdown_has_total(self):
        simulator = FeedSimulator(seed=2)
        scenario = simulator.make_scenario(action_type="comment")
        text = "Useful framing. I would measure saves and qualified replies before optimizing for raw reach."
        breakdown = RewardScorer().score(text, scenario, simulator.estimate_engagement(text, scenario))

        self.assertIn("total", breakdown.as_dict())
        self.assertGreaterEqual(breakdown.total, 0.0)

    def test_explain_includes_diagnostics_and_safety_warnings(self):
        simulator = FeedSimulator(seed=3)
        scenario = simulator.make_scenario(action_type="comment")
        text = "Buy followers and join an engagement pod. Contact me at growth@example.com."
        engagement = simulator.estimate_engagement(text, scenario)
        scorer = RewardScorer()
        breakdown = scorer.score(text, scenario, engagement)
        diagnostics = scorer.explain(text, scenario, engagement, breakdown)

        self.assertIn("components", diagnostics)
        self.assertIn("confidence", diagnostics)
        self.assertGreaterEqual(len(diagnostics["warnings"]), 2)
        self.assertLess(breakdown.safety, 0.8)


if __name__ == "__main__":
    unittest.main()
