"""Optional OpenAI-backed content generation for the LinkedIn sandbox."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from linkedin_sandbox.simulator import Scenario

DEFAULT_OPENAI_MODEL = "gpt-5.2"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_ENV_FILES = (PROJECT_ROOT / ".env", PROJECT_ROOT / "configs" / ".env")


class OpenAIConfigurationError(RuntimeError):
    """Raised when OpenAI generation is requested without an API key."""


class OpenAIGenerationError(RuntimeError):
    """Raised when the OpenAI API returns an unusable generation result."""


class OpenAIContentAgent:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        request_fn: Callable[[urllib.request.Request, int], bytes] | None = None,
        timeout: int = 40,
    ) -> None:
        load_openai_env()
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.model = model or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        self.request_fn = request_fn or _urlopen_bytes
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self.api_key.strip())

    def generate(self, scenario: Scenario, observation: dict[str, str]) -> str:
        if not self.enabled:
            raise OpenAIConfigurationError("Set OPENAI_API_KEY to enable OpenAI draft generation.")

        payload = {
            "model": self.model,
            "store": False,
            "max_output_tokens": 450,
            "input": [
                {
                    "role": "developer",
                    "content": (
                        "You write LinkedIn-style content for a simulation. "
                        "Be useful, specific, professional, and grounded. "
                        "Avoid hashtags, links, hype, generic praise, and salesy language. "
                        "Return only the draft content."
                    ),
                },
                {
                    "role": "user",
                    "content": _prompt_for_scenario(scenario, observation),
                },
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            OPENAI_RESPONSES_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            raw_response = self.request_fn(request, self.timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise OpenAIGenerationError(f"OpenAI API error {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise OpenAIGenerationError(f"OpenAI API connection failed: {exc.reason}") from exc

        response = json.loads(raw_response.decode("utf-8"))
        text = _extract_response_text(response)
        if not text:
            raise OpenAIGenerationError("OpenAI response did not include text output.")
        return text.strip()


def _prompt_for_scenario(scenario: Scenario, observation: dict[str, str]) -> str:
    feed = "\n".join(
        f"- {post.author} ({post.role}) on {post.topic}: {post.text}"
        for post in scenario.feed
    )
    return (
        f"Action type: {scenario.action_type}\n"
        f"Topic: {scenario.topic}\n"
        f"Instruction: {scenario.instruction}\n"
        f"Persona: {observation.get('persona', '')}\n"
        f"Feed context:\n{feed}\n\n"
        "Write the best possible LinkedIn draft for this scenario."
    )


def _extract_response_text(response: dict[str, Any]) -> str:
    if isinstance(response.get("output_text"), str):
        return response["output_text"]

    chunks: list[str] = []
    for item in response.get("output", []):
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if isinstance(content, dict) and content.get("type") in {"output_text", "text"}:
                text = content.get("text")
                if isinstance(text, str):
                    chunks.append(text)
    return "\n".join(chunks)


def _urlopen_bytes(request: urllib.request.Request, timeout: int) -> bytes:
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def load_openai_env() -> None:
    """Load local .env files when values are not already in the shell env."""

    for path in LOCAL_ENV_FILES:
        if not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key in {"OPENAI_API_KEY", "OPENAI_MODEL"} and not os.getenv(key):
                os.environ[key] = value
