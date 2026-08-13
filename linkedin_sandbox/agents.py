"""Agents that can act inside the LinkedIn sandbox."""

from __future__ import annotations

import random
from typing import Protocol


class Agent(Protocol):
    def act(self, observation: dict[str, str]) -> str:
        ...


class RandomAgent:
    def __init__(self, seed: int | None = None) -> None:
        self.random = random.Random(seed)

    def act(self, observation: dict[str, str]) -> str:
        openings = (
            "A useful lesson I learned recently:",
            "Most teams miss this:",
            "The practical version is simpler:",
            "One thing worth testing this week:",
        )
        bodies = (
            "Start with the smallest customer problem you can measure. Ship one improvement, then ask what changed.",
            "The best signal is not applause. It is whether someone changes behavior after reading your idea.",
            "Good strategy usually looks boring from the outside because it is built from repeated feedback loops.",
        )
        closers = (
            "What would you measure first?",
            "That is the part I would optimize before scaling.",
            "Small, honest loops beat large vague plans.",
        )
        return "\n\n".join(
            [
                self.random.choice(openings),
                self.random.choice(bodies),
                self.random.choice(closers),
            ]
        )


class TemplateAgent:
    """Deterministic baseline that uses observation text to produce decent content."""

    def act(self, observation: dict[str, str]) -> str:
        instruction = observation.get("instruction", "")
        topic = _extract_topic(instruction)
        if "comment" in instruction.lower() or "reply" in instruction.lower():
            return self._comment(topic)
        return self._post(topic)

    @staticmethod
    def _post(topic: str) -> str:
        return (
            f"The hard part of {topic} is not the tool choice.\n\n"
            "It is building a feedback loop that tells you whether the work is actually useful.\n\n"
            "A simple version:\n"
            "1. Pick one audience with a painful problem.\n"
            "2. Write the smallest useful idea or workflow.\n"
            "3. Measure saves, replies, and follow-up questions.\n"
            "4. Keep the parts people act on and cut the rest.\n\n"
            "In practice, the strongest content does not just sound smart. It helps someone make a better decision.\n\n"
            "What signal would you trust most before scaling it?"
        )

    @staticmethod
    def _comment(topic: str) -> str:
        return (
            f"This matches what I have seen with {topic}: the useful signal is not raw reach, "
            "it is whether the right audience asks sharper questions afterward. I would measure "
            "saved posts, qualified replies, and follow-up actions before optimizing for likes."
        )


class HuggingFaceAgent:
    """Optional adapter for local open-weight models such as Qwen.

    Install with `python3 -m pip install -e ".[llm]"` before using this class.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-1.7B", max_new_tokens: int = 220) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        except ImportError as exc:
            raise ImportError("Install optional LLM dependencies with `python3 -m pip install -e \".[llm]\"`.") from exc

        self.max_new_tokens = max_new_tokens
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
        self.generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

    def act(self, observation: dict[str, str]) -> str:
        prompt = (
            "You are writing inside a simulated LinkedIn environment.\n"
            f"Persona: {observation.get('persona', '')}\n"
            f"Feed context:\n{observation.get('feed', '')}\n\n"
            f"Task: {observation.get('instruction', '')}\n"
            "Write only the LinkedIn content. Avoid hashtags, hype, and generic phrases.\n"
        )
        result = self.generator(prompt, max_new_tokens=self.max_new_tokens, do_sample=True, temperature=0.8)
        generated = result[0]["generated_text"]
        return generated[len(prompt) :].strip()


def _extract_topic(instruction: str) -> str:
    lowered = instruction.lower()
    markers = ("about ", "on ")
    for marker in markers:
        if marker in lowered:
            after = instruction[lowered.index(marker) + len(marker) :]
            return after.split(" for ")[0].split(".")[0].strip() or "LinkedIn content"
    return "LinkedIn content"
