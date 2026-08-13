import json
import tempfile
import unittest
from pathlib import Path

from linkedin_sandbox.config import SandboxConfig
from linkedin_sandbox.history import HistoryStore, normalize_profile
from linkedin_sandbox.openai_agent import OpenAIConfigurationError, OpenAIContentAgent
from linkedin_sandbox.server import ScenarioRegistry


class ServerRegistryTests(unittest.TestCase):
    def test_create_returns_scenario_and_template_output(self):
        registry = ScenarioRegistry()
        payload = registry.create(seed=42, action_type="post")

        self.assertIn("scenario_id", payload)
        self.assertEqual(payload["scenario"]["action_type"], "post")
        self.assertIn("instruction", payload["observation"])
        self.assertGreater(len(payload["template_output"]), 0)

    def test_score_rates_content_against_stored_scenario(self):
        registry = ScenarioRegistry()
        payload = registry.create(seed=42, action_type="post")
        result = registry.score(
            scenario_id=payload["scenario_id"],
            content=payload["template_output"],
        )

        self.assertGreater(result["reward"], 0.0)
        self.assertIn("reward_breakdown", result)
        self.assertIn("engagement", result)
        self.assertIn("summary", result)
        self.assertIn("diagnostics", result)
        self.assertIn("score_groups", result)

    def test_score_rejects_blank_content(self):
        registry = ScenarioRegistry()
        payload = registry.create(seed=42, action_type="post")

        with self.assertRaises(ValueError):
            registry.score(scenario_id=payload["scenario_id"], content="   ")

    def test_template_output_reuses_stored_scenario(self):
        registry = ScenarioRegistry()
        payload = registry.create(seed=42, action_type="post")

        self.assertEqual(
            registry.template_output(payload["scenario_id"]),
            payload["template_output"],
        )

    def test_same_seed_scenario_and_content_score_deterministically(self):
        content = (
            "The hard part of go-to-market is feedback quality.\n\n"
            "A useful loop is simple:\n"
            "1. Pick one customer workflow.\n"
            "2. Ship a small test.\n"
            "3. Measure qualified replies.\n\n"
            "What signal would you trust before scaling?"
        )
        registry = ScenarioRegistry()
        first = registry.create(seed=42, action_type="post")
        second = registry.create(seed=42, action_type="post")

        first_score = registry.score(scenario_id=first["scenario_id"], content=content)
        second_score = registry.score(scenario_id=second["scenario_id"], content=content)

        self.assertEqual(first_score["reward"], second_score["reward"])
        self.assertEqual(first_score["engagement"], second_score["engagement"])

    def test_registry_prunes_oldest_scenarios(self):
        registry = ScenarioRegistry(config=SandboxConfig(max_scenarios=1))
        first = registry.create(seed=1, action_type="post")
        second = registry.create(seed=2, action_type="post")

        self.assertGreater(len(registry.template_output(second["scenario_id"])), 0)
        with self.assertRaises(KeyError):
            registry.template_output(first["scenario_id"])


class OpenAIContentAgentTests(unittest.TestCase):
    def test_openai_agent_requires_api_key(self):
        registry = ScenarioRegistry()
        payload = registry.create(seed=42, action_type="post")
        record = registry._records[payload["scenario_id"]]
        agent = OpenAIContentAgent(api_key="")

        with self.assertRaises(OpenAIConfigurationError):
            agent.generate(record.scenario, record.observation)

    def test_openai_agent_extracts_generated_text(self):
        registry = ScenarioRegistry()
        payload = registry.create(seed=42, action_type="post")
        record = registry._records[payload["scenario_id"]]

        def fake_request(request, timeout):
            self.assertIn("/v1/responses", request.full_url)
            self.assertGreater(timeout, 0)
            return json.dumps({"output_text": "A generated LinkedIn draft."}).encode("utf-8")

        agent = OpenAIContentAgent(api_key="test-key", model="test-model", request_fn=fake_request)
        self.assertEqual(agent.generate(record.scenario, record.observation), "A generated LinkedIn draft.")


class HistoryStoreTests(unittest.TestCase):
    def test_history_store_saves_recent_profile_records(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = HistoryStore(Path(tmpdir) / "history.sqlite3", legacy_json_path=None)
            registry = ScenarioRegistry()
            payload = registry.create(seed=42, action_type="post")
            result = registry.score(
                scenario_id=payload["scenario_id"],
                content=payload["template_output"],
            )

            store.save_score(
                profile="  Alex  ",
                scenario=payload["scenario"],
                result=result,
                label="Draft A",
            )
            recent = store.recent(profile="Alex")

            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["profile"], "Alex")
            self.assertEqual(recent[0]["label"], "Draft A")
            self.assertIn("diagnostics", recent[0])

    def test_history_store_stats_delete_and_clear_profile(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = HistoryStore(Path(tmpdir) / "history.sqlite3", legacy_json_path=None)
            scenario = {"action_type": "post", "topic": "testing", "persona": {"name": "Alex"}}
            result = {
                "reward": 3.0,
                "summary": {},
                "engagement": {},
                "diagnostics": {},
                "content": "A draft.",
            }
            first = store.save_score(profile="Alex", scenario=scenario, result=result, label="Draft A")
            store.save_score(profile="Alex", scenario=scenario, result={**result, "reward": 4.0}, label="Draft B")

            stats = store.stats(profile="Alex")
            self.assertEqual(stats["count"], 2)
            self.assertEqual(stats["average_reward"], 3.5)
            self.assertTrue(store.delete(profile="Alex", record_id=first["id"]))
            self.assertEqual(store.stats(profile="Alex")["count"], 1)
            self.assertEqual(store.clear_profile(profile="Alex"), 1)
            self.assertEqual(store.recent(profile="Alex"), [])

    def test_history_store_imports_legacy_json_once(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_path = Path(tmpdir) / "history.json"
            legacy_path.write_text(
                json.dumps(
                    [
                        {
                            "id": "legacy-id",
                            "created_at": 123,
                            "profile": "Alex",
                            "label": "Draft A",
                            "scenario": {"topic": "legacy"},
                            "reward": 2.5,
                            "summary": {},
                            "engagement": {},
                            "content": "Legacy draft.",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            store = HistoryStore(Path(tmpdir) / "history.sqlite3", legacy_json_path=legacy_path)

            recent = store.recent(profile="Alex")

            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["id"], "legacy-id")

    def test_normalize_profile_falls_back_to_guest(self):
        self.assertEqual(normalize_profile("   "), "Guest")


if __name__ == "__main__":
    unittest.main()
