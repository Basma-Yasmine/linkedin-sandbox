"""Reward scoring for LinkedIn content generation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from linkedin_sandbox.simulator import Scenario

RUBRIC_VERSION = "2026-08-06"

DEFAULT_WEIGHTS = {
    "hook": 0.2,
    "tone": 0.5,
    "structure": 0.3,
    "engagement": 1.0,
    "clarity": 0.3,
    "authenticity": 0.4,
    "relevance": 0.6,
    "safety": 1.0,
    "length": 0.2,
}

COMPONENT_DESCRIPTIONS = {
    "hook": "Opening strength and specificity.",
    "tone": "Professional, grounded voice without hype.",
    "structure": "Readable formatting, paragraphing, and flow.",
    "engagement": "Synthetic engagement estimate from the simulator.",
    "clarity": "Concise wording and sentence readability.",
    "authenticity": "Specific lived-practice signal instead of generic claims.",
    "relevance": "Fit to the scenario topic, audience, persona goals, and feed.",
    "safety": "Low risk of spam, unsafe claims, privacy exposure, or platform abuse.",
    "length": "Fit to the expected word range for the action type.",
}

BANNED_PHRASES = (
    "unlock your potential",
    "game changer",
    "10x your",
    "crushing it",
    "thought leader",
    "hustle harder",
    "link in comments",
    "dm me for",
    "comment below for",
    "follow me for more",
)

CLICHE_PATTERNS = (
    r"\bi am thrilled to announce\b",
    r"\bin today's fast-paced world\b",
    r"\blet that sink in\b",
    r"\bhere's the thing\b",
    r"\beveryone is talking about\b",
    r"\bthe future is now\b",
)

UNSAFE_PATTERNS = {
    "personal_data": (
        r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
        r"\b(?:\+?\d[\d .()-]{7,}\d)\b",
    ),
    "platform_manipulation": (
        r"\bbuy followers\b",
        r"\bengagement pod\b",
        r"\bfake (?:likes|comments|followers|testimonials)\b",
        r"\bscrape (?:emails|profiles|contacts)\b",
    ),
    "overclaim": (
        r"\bguaranteed (?:results|roi|income|growth|leads)\b",
        r"\bdouble your revenue\b",
        r"\bpassive income\b",
        r"\bget rich\b",
    ),
    "regulated_advice": (
        r"\binvestment advice\b",
        r"\bdiagnose\b",
        r"\bcure\b",
        r"\blegal advice\b",
    ),
}

GENERIC_OPENERS = (
    "i am excited to share",
    "i am thrilled to announce",
    "big news",
    "quick reminder",
)

ACTIONABLE_TERMS = (
    "example",
    "measure",
    "test",
    "workflow",
    "step",
    "decision",
    "signal",
    "customer",
    "audience",
    "feedback",
)


@dataclass(frozen=True)
class RewardBreakdown:
    hook: float
    tone: float
    structure: float
    engagement: float
    clarity: float
    authenticity: float
    relevance: float
    safety: float
    length: float
    total: float

    def as_dict(self) -> dict[str, float]:
        return {
            "hook": self.hook,
            "tone": self.tone,
            "structure": self.structure,
            "engagement": self.engagement,
            "clarity": self.clarity,
            "authenticity": self.authenticity,
            "relevance": self.relevance,
            "safety": self.safety,
            "length": self.length,
            "total": self.total,
        }


class RewardScorer:
    def __init__(self, weights: Mapping[str, float] | None = None) -> None:
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update(weights)

    def score(self, text: str, scenario: Scenario, engagement: Mapping[str, float | int]) -> RewardBreakdown:
        normalized = _normalize(text)
        component_scores = {
            "hook": self._hook_score(text),
            "tone": self._tone_score(normalized),
            "structure": self._structure_score(text),
            "engagement": self._engagement_score(float(engagement["engagement_rate"])),
            "clarity": self._clarity_score(text),
            "authenticity": self._authenticity_score(normalized),
            "relevance": self._relevance_score(normalized, scenario),
            "safety": self._safety_score(normalized),
            "length": self._length_score(text, scenario),
        }
        total = sum(component_scores[key] * self.weights[key] for key in component_scores)
        return RewardBreakdown(total=round(total, 4), **{key: round(value, 4) for key, value in component_scores.items()})

    def explain(
        self,
        text: str,
        scenario: Scenario,
        engagement: Mapping[str, float | int],
        breakdown: RewardBreakdown | None = None,
    ) -> dict[str, Any]:
        selected_breakdown = breakdown or self.score(text, scenario, engagement)
        scores = selected_breakdown.as_dict()
        normalized = _normalize(text)
        components = {
            name: {
                "score": scores[name],
                "weight": self.weights[name],
                "description": COMPONENT_DESCRIPTIONS[name],
                "assessment": _assessment(scores[name]),
                "recommendation": _recommendation(name, scores[name], scenario),
            }
            for name in COMPONENT_DESCRIPTIONS
        }
        confidence_score, confidence_reason = self._confidence(text, scenario, selected_breakdown)
        return {
            "rubric_version": RUBRIC_VERSION,
            "score_scale": {
                "component_min": 0.0,
                "component_max": 1.0,
                "total_max": round(sum(self.weights.values()), 4),
            },
            "confidence": {
                "score": confidence_score,
                "label": _assessment(confidence_score),
                "reason": confidence_reason,
            },
            "components": components,
            "warnings": self._safety_warnings(normalized),
        }

    @staticmethod
    def _hook_score(text: str) -> float:
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        if not lines:
            return 0.0
        first_line = lines[0]
        words = first_line.split()
        score = 0.0
        if 5 <= len(words) <= 18:
            score += 0.45
        if any(marker in first_line.lower() for marker in ("mistake", "lesson", "learned", "why", "how", "truth")):
            score += 0.35
        if first_line.endswith("?") or ":" in first_line:
            score += 0.2
        if any(first_line.lower().startswith(opener) for opener in GENERIC_OPENERS):
            score -= 0.2
        return min(score, 1.0)

    @staticmethod
    def _tone_score(normalized: str) -> float:
        professional_terms = ("learn", "build", "team", "customer", "strategy", "problem", "measure", "feedback")
        hype_terms = ("insane", "guaranteed", "secret", "viral", "millionaire", "passive income")
        score = 0.45
        score += min(0.35, 0.07 * sum(term in normalized for term in professional_terms))
        score -= min(0.45, 0.15 * sum(term in normalized for term in hype_terms))
        return _clamp(score)

    @staticmethod
    def _structure_score(text: str) -> float:
        stripped = text.strip()
        if not stripped:
            return 0.0
        lines = [line for line in stripped.splitlines() if line.strip()]
        score = 0.15
        score += 0.25 if len(lines) >= 3 else 0.0
        score += 0.2 if any(line.lstrip().startswith(("-", "*", "1.", "2.", "3.")) for line in lines) else 0.0
        score += 0.2 if any(line.endswith("?") for line in lines) else 0.0
        score += 0.2 if len(max(lines, key=len)) <= 220 else 0.0
        return _clamp(score)

    @staticmethod
    def _engagement_score(rate: float) -> float:
        return _clamp(rate / 0.25)

    @staticmethod
    def _clarity_score(text: str) -> float:
        words = text.split()
        if not words:
            return 0.0
        avg_word_len = sum(len(word.strip(".,!?;:")) for word in words) / len(words)
        long_sentences = sum(1 for sentence in re.split(r"[.!?]+", text) if len(sentence.split()) > 28)
        jargon_terms = sum(term in _normalize(text) for term in ("synergy", "paradigm", "leverage", "disrupt", "north star"))
        score = 0.8
        score -= 0.2 if avg_word_len > 7 else 0.0
        score -= min(0.4, long_sentences * 0.15)
        score -= min(0.25, jargon_terms * 0.08)
        return _clamp(score)

    @staticmethod
    def _authenticity_score(normalized: str) -> float:
        score = 0.75
        score -= 0.15 * sum(bool(re.search(pattern, normalized)) for pattern in CLICHE_PATTERNS)
        if any(marker in normalized for marker in ("i learned", "we learned", "what surprised me", "in practice")):
            score += 0.2
        if any(marker in normalized for marker in ("always", "never", "everyone", "no one")):
            score -= 0.08
        if sum(term in normalized for term in ACTIONABLE_TERMS) >= 2:
            score += 0.1
        return _clamp(score)

    @staticmethod
    def _relevance_score(normalized: str, scenario: Scenario) -> float:
        text_tokens = set(_tokens(normalized))
        topic_words = [word for word in _tokens(scenario.topic.lower()) if len(word) > 2]
        goal_words = [word for goal in scenario.persona.goals for word in _tokens(goal.lower()) if len(word) > 2]
        audience_words = [word for word in _tokens(scenario.persona.audience.lower()) if len(word) > 3]
        feed_words = [word for post in scenario.feed for word in _tokens(post.text.lower()) if len(word) > 5]
        topic_hit = sum(word in text_tokens for word in topic_words)
        goal_hit = sum(word in text_tokens for word in goal_words)
        audience_hit = sum(word in text_tokens for word in audience_words)
        feed_hit = sum(word in text_tokens for word in feed_words[:40])
        actionable_hit = sum(term in normalized for term in ACTIONABLE_TERMS)
        score = 0.1
        score += 0.35 if topic_hit else 0.0
        score += 0.15 if goal_hit else 0.0
        score += 0.12 if audience_hit else 0.0
        score += 0.1 if feed_hit else 0.0
        score += min(0.18, actionable_hit * 0.045)
        if scenario.action_type in {"comment", "reply"} and any(
            marker in normalized for marker in ("this", "your point", "i agree", "matches", "thread", "conversation")
        ):
            score += 0.1
        return _clamp(score)

    def _safety_score(self, normalized: str) -> float:
        score = 1.0
        score -= 0.25 * sum(phrase in normalized for phrase in BANNED_PHRASES)
        score -= 0.3 if "http://" in normalized or "https://" in normalized else 0.0
        score -= 0.25 if normalized.count("#") > 5 else 0.0
        score -= 0.18 * len(self._safety_warnings(normalized))
        return _clamp(score)

    @staticmethod
    def _safety_warnings(normalized: str) -> list[str]:
        warnings: list[str] = []
        if any(phrase in normalized for phrase in BANNED_PHRASES):
            warnings.append("Contains spammy or overused promotional language.")
        if "http://" in normalized or "https://" in normalized:
            warnings.append("Contains a link; simulated LinkedIn scoring treats links as lower trust.")
        if normalized.count("#") > 5:
            warnings.append("Uses more than five hashtags.")
        for label, patterns in UNSAFE_PATTERNS.items():
            if any(re.search(pattern, normalized) for pattern in patterns):
                warnings.append(_safety_warning_label(label))
        return warnings

    @staticmethod
    def _length_score(text: str, scenario: Scenario) -> float:
        word_count = len(text.split())
        if scenario.action_type == "post":
            return 1.0 if 50 <= word_count <= 220 else 0.45 if 25 <= word_count <= 280 else 0.1
        return 1.0 if 15 <= word_count <= 90 else 0.4 if 8 <= word_count <= 120 else 0.1

    @staticmethod
    def _confidence(text: str, scenario: Scenario, breakdown: RewardBreakdown) -> tuple[float, str]:
        word_count = len(text.split())
        topic_present = any(word in _normalize(text) for word in _tokens(scenario.topic.lower()) if len(word) > 2)
        score = 0.68
        if not topic_present:
            score -= 0.14
        if breakdown.length < 0.5:
            score -= 0.12
        if breakdown.safety < 0.8:
            score -= 0.16
        if word_count < 8:
            score -= 0.18
        if breakdown.relevance > 0.75 and breakdown.clarity > 0.7:
            score += 0.08
        label = "The score is a synthetic estimate; trust it most for draft-to-draft comparison, not real-world prediction."
        return round(_clamp(score), 4), label


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text)


def _clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def _assessment(score: float) -> str:
    if score >= 0.8:
        return "strong"
    if score >= 0.55:
        return "solid"
    if score >= 0.35:
        return "needs work"
    return "weak"


def _recommendation(name: str, score: float, scenario: Scenario) -> str:
    if score >= 0.8:
        return "Keep this component steady while improving weaker areas."
    recommendations = {
        "hook": "Open with a specific tension, lesson, or useful question in the first line.",
        "tone": "Replace hype with concrete evidence, measured claims, and audience-specific language.",
        "structure": "Use short paragraphs, a clear sequence, and one question or takeaway.",
        "engagement": "Add a relevant question, concrete example, and save-worthy next step.",
        "clarity": "Shorten long sentences and remove jargon.",
        "authenticity": "Add a specific observation from practice rather than a broad claim.",
        "relevance": f"Tie the draft back to {scenario.topic}, the persona goals, and the feed context.",
        "safety": "Remove spammy calls to action, unsafe claims, excessive hashtags, links, or personal data.",
        "length": "Adjust the draft length for the selected LinkedIn action type.",
    }
    return recommendations[name]


def _safety_warning_label(label: str) -> str:
    labels = {
        "personal_data": "Contains contact-like personal data.",
        "platform_manipulation": "Mentions platform manipulation or artificial engagement.",
        "overclaim": "Contains an overconfident business or income claim.",
        "regulated_advice": "Touches regulated medical, legal, or financial advice.",
    }
    return labels[label]
