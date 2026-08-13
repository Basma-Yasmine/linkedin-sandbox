"""Small HTTP server for the interactive LinkedIn sandbox frontend."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from linkedin_sandbox.agents import TemplateAgent
from linkedin_sandbox.config import SandboxConfig, load_config
from linkedin_sandbox.env import LinkedInEnv
from linkedin_sandbox.history import HistoryStore, normalize_profile
from linkedin_sandbox.openai_agent import (
    DEFAULT_OPENAI_MODEL,
    OpenAIConfigurationError,
    OpenAIContentAgent,
    OpenAIGenerationError,
    load_openai_env,
)
from linkedin_sandbox.rewards import RewardScorer
from linkedin_sandbox.simulator import ActionType, FeedSimulator, Scenario

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
CONFIG = load_config()
VALID_ACTION_TYPES: tuple[ActionType, ...] = tuple(CONFIG.actions)  # type: ignore[assignment]
MAX_CONTENT_CHARS = CONFIG.max_content_chars
MAX_JSON_BODY_BYTES = CONFIG.max_json_body_bytes


class PayloadTooLarge(ValueError):
    """Raised when a JSON request body exceeds the configured limit."""


@dataclass(frozen=True)
class ScenarioRecord:
    scenario: Scenario
    observation: dict[str, str]
    seed: int
    action_type: ActionType | None
    template_output: str
    created_at: float


class ScenarioRegistry:
    """In-memory scenario store for one local server process."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or CONFIG
        self._records: dict[str, ScenarioRecord] = {}
        self._lock = threading.Lock()

    def create(self, *, seed: int = 42, action_type: ActionType | None = None) -> dict[str, Any]:
        env = LinkedInEnv(max_steps=1, seed=seed, config=self.config)
        observation, info = env.reset(options={"action_type": action_type} if action_type else None)
        template_output = TemplateAgent().act(observation)
        scenario_id = uuid.uuid4().hex
        record = ScenarioRecord(
            scenario=info["scenario"],
            observation=observation,
            seed=seed,
            action_type=action_type,
            template_output=template_output,
            created_at=time.time(),
        )
        with self._lock:
            self._prune_locked()
            self._records[scenario_id] = record
        return self._scenario_payload(scenario_id, record)

    def score(self, *, scenario_id: str, content: str) -> dict[str, Any]:
        record = self._record(scenario_id)
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Content is required before scoring.")
        if len(cleaned) > MAX_CONTENT_CHARS:
            raise ValueError(f"Content must be {MAX_CONTENT_CHARS} characters or less.")

        simulator = FeedSimulator(seed=_score_seed(record.seed, record.scenario, cleaned))
        engagement = simulator.estimate_engagement(cleaned, record.scenario)
        scorer = RewardScorer(weights=self.config.reward_weights)
        breakdown = scorer.score(cleaned, record.scenario, engagement)
        diagnostics = scorer.explain(cleaned, record.scenario, engagement, breakdown)
        return {
            "scenario_id": scenario_id,
            "content": cleaned,
            "reward": breakdown.total,
            "reward_breakdown": breakdown.as_dict(),
            "score_groups": _score_groups(breakdown.as_dict()),
            "engagement": engagement,
            "summary": _score_summary(breakdown.as_dict(), diagnostics),
            "diagnostics": diagnostics,
        }

    def template_output(self, scenario_id: str) -> str:
        return self._record(scenario_id).template_output

    def generate_openai(self, scenario_id: str) -> str:
        record = self._record(scenario_id)
        return OpenAIContentAgent().generate(record.scenario, record.observation)

    def scenario_dict(self, scenario_id: str) -> dict[str, Any]:
        return _scenario_to_dict(self._record(scenario_id).scenario)

    def _record(self, scenario_id: str) -> ScenarioRecord:
        with self._lock:
            record = self._records.get(scenario_id)
            if record is None:
                raise KeyError("Scenario not found. Generate a new scenario and try again.")
            if self._is_expired(record):
                del self._records[scenario_id]
                raise KeyError("Scenario expired. Generate a new scenario and try again.")
            return record

    def _is_expired(self, record: ScenarioRecord) -> bool:
        ttl = self.config.scenario_ttl_seconds
        return ttl > 0 and time.time() - record.created_at > ttl

    def _prune_locked(self) -> None:
        expired_ids = [scenario_id for scenario_id, record in self._records.items() if self._is_expired(record)]
        for scenario_id in expired_ids:
            del self._records[scenario_id]
        overflow = len(self._records) - self.config.max_scenarios + 1
        if overflow <= 0:
            return
        oldest_ids = sorted(self._records, key=lambda scenario_id: self._records[scenario_id].created_at)
        for scenario_id in oldest_ids[:overflow]:
            del self._records[scenario_id]

    @staticmethod
    def _scenario_payload(scenario_id: str, record: ScenarioRecord) -> dict[str, Any]:
        return {
            "scenario_id": scenario_id,
            "seed": record.seed,
            "selected_action_type": record.action_type,
            "scenario": _scenario_to_dict(record.scenario),
            "observation": record.observation,
            "template_output": record.template_output,
        }


REGISTRY = ScenarioRegistry(config=CONFIG)
HISTORY = HistoryStore(max_records=CONFIG.history_max_records)


class SandboxRequestHandler(BaseHTTPRequestHandler):
    server_version = "LinkedInSandboxHTTP/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            load_openai_env()
            self._write_json(
                {
                    "ok": True,
                    "service": "linkedin-sandbox",
                    "flow": "scenario -> content -> engagement -> reward",
                    "synthetic_scores": True,
                    "max_content_chars": MAX_CONTENT_CHARS,
                    "openai_enabled": bool(os.getenv("OPENAI_API_KEY", "").strip()),
                    "openai_model": os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
                }
            )
            return
        if parsed.path == "/api/scenario":
            self._handle_scenario(parse_qs(parsed.query))
            return
        if parsed.path == "/api/history/export":
            self._handle_history_export(parse_qs(parsed.query))
            return
        if parsed.path == "/api/history":
            self._handle_history(parse_qs(parsed.query))
            return
        self._serve_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/score":
            self._handle_score()
            return
        if parsed.path == "/api/compare":
            self._handle_compare()
            return
        if parsed.path == "/api/generate":
            self._handle_generate()
            return
        if parsed.path == "/api/profile":
            self._handle_profile()
            return
        self._write_json({"error": "Route not found."}, status=HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/history":
            self._handle_history_delete(parse_qs(parsed.query))
            return
        self._write_json({"error": "Route not found."}, status=HTTPStatus.NOT_FOUND)

    def _handle_score(self) -> None:
        try:
            payload = self._read_json()
            scenario_id = str(payload.get("scenario_id", ""))
            result = REGISTRY.score(
                scenario_id=scenario_id,
                content=str(payload.get("content", "")),
            )
            result["label"] = str(payload.get("label", "Draft"))
            result["profile"] = normalize_profile(str(payload.get("profile", "Guest")))
            result["history"] = HISTORY.save_score(
                profile=result["profile"],
                scenario=REGISTRY.scenario_dict(scenario_id),
                result=result,
                label=result["label"],
            )
        except KeyError as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            return
        except PayloadTooLarge as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        except (json.JSONDecodeError, ValueError) as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        self._write_json(result)

    def _handle_compare(self) -> None:
        try:
            payload = self._read_json()
            scenario_id = str(payload.get("scenario_id", ""))
            profile = normalize_profile(str(payload.get("profile", "Guest")))
            drafts = payload.get("drafts", [])
            if not isinstance(drafts, list) or len(drafts) < 2:
                raise ValueError("Provide at least two drafts to compare.")
            results = []
            for draft in drafts[:4]:
                if not isinstance(draft, dict):
                    raise ValueError("Each draft must be an object with label and content.")
                label = str(draft.get("label", "Draft"))
                result = REGISTRY.score(scenario_id=scenario_id, content=str(draft.get("content", "")))
                result["label"] = label
                result["profile"] = profile
                result["history"] = HISTORY.save_score(
                    profile=profile,
                    scenario=REGISTRY.scenario_dict(scenario_id),
                    result=result,
                    label=label,
                )
                results.append(result)
            winner = max(results, key=lambda item: item["reward"])
            report = _comparison_report(results, winner)
            self._write_json(
                {
                    "scenario_id": scenario_id,
                    "profile": profile,
                    "winner_label": winner["label"],
                    "winner_reward": winner["reward"],
                    "report": report,
                    "component_deltas": report["component_deltas"],
                    "results": results,
                }
            )
        except KeyError as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
        except PayloadTooLarge as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        except (json.JSONDecodeError, ValueError) as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def _handle_generate(self) -> None:
        try:
            payload = self._read_json()
            scenario_id = str(payload.get("scenario_id", ""))
            source = str(payload.get("source", "template"))
            if source == "openai":
                content = REGISTRY.generate_openai(scenario_id)
                result = {
                    "source": "openai",
                    "model": os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
                    "content": content,
                }
            elif source == "template":
                result = {
                    "source": "template",
                    "content": REGISTRY.template_output(scenario_id),
                }
            else:
                raise ValueError("Source must be template or openai.")
        except OpenAIConfigurationError as exc:
            self._write_json({"error": str(exc), "openai_enabled": False}, status=HTTPStatus.BAD_REQUEST)
            return
        except OpenAIGenerationError as exc:
            self._write_json({"error": str(exc), "openai_enabled": True}, status=HTTPStatus.BAD_GATEWAY)
            return
        except KeyError as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            return
        except PayloadTooLarge as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        except (json.JSONDecodeError, ValueError) as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        self._write_json(result)

    def _handle_profile(self) -> None:
        try:
            payload = self._read_json()
            profile = normalize_profile(str(payload.get("profile", "Guest")))
        except PayloadTooLarge as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        except (json.JSONDecodeError, ValueError) as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        self._write_json(_history_payload(profile, include_all=False))

    def log_message(self, format: str, *args: Any) -> None:
        print(f"{self.address_string()} - {format % args}")

    def _handle_scenario(self, query: dict[str, list[str]]) -> None:
        try:
            seed = _parse_seed(query.get("seed", [str(CONFIG.seed)])[0])
            action_type = _parse_action_type(query.get("action_type", [""])[0])
            payload = REGISTRY.create(seed=seed, action_type=action_type)
        except ValueError as exc:
            self._write_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        self._write_json(payload)

    def _handle_history(self, query: dict[str, list[str]]) -> None:
        profile = normalize_profile(query.get("profile", ["Guest"])[0])
        self._write_json(_history_payload(profile, include_all=False))

    def _handle_history_export(self, query: dict[str, list[str]]) -> None:
        profile = normalize_profile(query.get("profile", ["Guest"])[0])
        self._write_json(_history_payload(profile, include_all=True))

    def _handle_history_delete(self, query: dict[str, list[str]]) -> None:
        profile = normalize_profile(query.get("profile", ["Guest"])[0])
        record_id = query.get("record_id", [""])[0]
        clear = query.get("clear", [""])[0].lower() in {"1", "true", "yes"}
        if clear:
            deleted = HISTORY.clear_profile(profile=profile)
            self._write_json({"deleted": deleted, **_history_payload(profile, include_all=False)})
            return
        if not record_id:
            self._write_json({"error": "record_id is required unless clear=true."}, status=HTTPStatus.BAD_REQUEST)
            return
        deleted = HISTORY.delete(profile=profile, record_id=record_id)
        if not deleted:
            self._write_json({"error": "History record not found."}, status=HTTPStatus.NOT_FOUND)
            return
        self._write_json({"deleted": 1, **_history_payload(profile, include_all=False)})

    def _serve_static(self, request_path: str) -> None:
        relative_path = unquote(request_path).lstrip("/") or "index.html"
        candidate = (FRONTEND_DIR / relative_path).resolve()
        if not _is_relative_to(candidate, FRONTEND_DIR.resolve()) or not candidate.is_file():
            self._write_json({"error": "Route not found."}, status=HTTPStatus.NOT_FOUND)
            return

        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        body = candidate.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Content-Length must be an integer.") from exc
        if content_length > MAX_JSON_BODY_BYTES:
            raise PayloadTooLarge(f"JSON body must be {MAX_JSON_BODY_BYTES} bytes or less.")
        body = self.rfile.read(content_length)
        try:
            parsed = json.loads(body.decode("utf-8") if body else "{}")
        except UnicodeDecodeError as exc:
            raise ValueError("JSON body must be UTF-8 encoded.") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object.")
        return parsed

    def _write_json(self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_security_headers()
        self.end_headers()
        self.wfile.write(body)

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'")


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), SandboxRequestHandler)
    print(f"Serving LinkedIn Sandbox on http://{host}:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="linkedin-sandbox-server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    run_server(host=args.host, port=args.port)
    return 0


def _parse_seed(value: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError("Seed must be an integer.") from exc


def _parse_action_type(value: str) -> ActionType | None:
    if not value:
        return None
    if value not in VALID_ACTION_TYPES:
        raise ValueError("Action type must be post, comment, or reply.")
    return value  # type: ignore[return-value]


def _score_seed(seed: int, scenario: Scenario, content: str) -> int:
    fingerprint = json.dumps(_scenario_to_dict(scenario), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(f"{seed}:{fingerprint}:{content}".encode()).hexdigest()
    return int(digest[:12], 16)


def _score_summary(breakdown: dict[str, float], diagnostics: dict[str, Any] | None = None) -> dict[str, Any]:
    components = {key: value for key, value in breakdown.items() if key != "total"}
    strongest = max(components, key=components.get)
    weakest = min(components, key=components.get)
    summary = {
        "strongest_component": strongest,
        "weakest_component": weakest,
        "total": breakdown["total"],
    }
    if diagnostics:
        summary["confidence"] = diagnostics.get("confidence", {})
        summary["warning_count"] = len(diagnostics.get("warnings", []))
    return summary


def _score_groups(breakdown: dict[str, float]) -> dict[str, float]:
    quality_keys = ("hook", "tone", "structure", "clarity", "authenticity", "relevance", "length")
    quality = sum(breakdown[key] for key in quality_keys) / len(quality_keys)
    return {
        "content_quality": round(quality, 4),
        "safety": round(breakdown["safety"], 4),
        "simulated_engagement": round(breakdown["engagement"], 4),
    }


def _comparison_report(results: list[dict[str, Any]], winner: dict[str, Any]) -> dict[str, Any]:
    sorted_results = sorted(results, key=lambda item: item["reward"], reverse=True)
    runner_up = sorted_results[1] if len(sorted_results) > 1 else None
    if runner_up is None:
        return {
            "winner_label": winner["label"],
            "score_delta": 0.0,
            "component_deltas": {},
            "deciding_components": [],
            "tradeoffs": [],
            "summary": f"{winner['label']} is the only scored draft.",
        }

    component_deltas = {
        key: round(winner["reward_breakdown"][key] - runner_up["reward_breakdown"][key], 4)
        for key in winner["reward_breakdown"]
        if key != "total"
    }
    deciding_components = sorted(component_deltas, key=lambda key: component_deltas[key], reverse=True)[:3]
    tradeoffs = [key for key in sorted(component_deltas, key=lambda key: component_deltas[key])[:3] if component_deltas[key] < 0]
    score_delta = round(winner["reward"] - runner_up["reward"], 4)
    return {
        "winner_label": winner["label"],
        "runner_up_label": runner_up["label"],
        "score_delta": score_delta,
        "component_deltas": component_deltas,
        "deciding_components": [
            {"component": key, "delta": component_deltas[key]} for key in deciding_components if component_deltas[key] > 0
        ],
        "tradeoffs": [{"component": key, "delta": component_deltas[key]} for key in tradeoffs],
        "summary": _comparison_summary(winner, runner_up, score_delta, component_deltas),
    }


def _comparison_summary(
    winner: dict[str, Any],
    runner_up: dict[str, Any],
    score_delta: float,
    component_deltas: dict[str, float],
) -> str:
    strongest_delta = max(component_deltas, key=component_deltas.get)
    return (
        f"{winner['label']} beat {runner_up['label']} by {score_delta:.3f}. "
        f"The biggest advantage was {strongest_delta} (+{component_deltas[strongest_delta]:.2f})."
    )


def _history_payload(profile: str, *, include_all: bool) -> dict[str, Any]:
    history = (
        HISTORY.all_for_profile(profile=profile)
        if include_all
        else HISTORY.recent(profile=profile, limit=CONFIG.history_recent_limit)
    )
    return {
        "profile": profile,
        "history": history,
        "stats": HISTORY.stats(profile=profile),
        "export": include_all,
    }


def _scenario_to_dict(scenario: Scenario) -> dict[str, Any]:
    return {
        "action_type": scenario.action_type,
        "topic": scenario.topic,
        "instruction": scenario.instruction,
        "persona": asdict(scenario.persona),
        "feed": [asdict(post) for post in scenario.feed],
    }


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
