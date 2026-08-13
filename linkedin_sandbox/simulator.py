"""Synthetic LinkedIn world state and engagement simulation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

ActionType = Literal["post", "comment", "reply"]


@dataclass(frozen=True)
class Persona:
    name: str
    role: str
    audience: str
    voice: str
    goals: tuple[str, ...]
    topics: tuple[str, ...]
    follower_count: int
    posting_cadence: str


@dataclass(frozen=True)
class FeedPost:
    author: str
    role: str
    topic: str
    text: str
    engagement_rate: float
    age_hours: int


@dataclass(frozen=True)
class Scenario:
    persona: Persona
    action_type: ActionType
    topic: str
    feed: tuple[FeedPost, ...]
    instruction: str


class FeedSimulator:
    """Creates scenarios and estimates engagement for generated content."""

    def __init__(self, seed: int | None = None) -> None:
        self.random = random.Random(seed)
        self.personas = (
            Persona(
                name="Aisha Khan",
                role="AI product founder",
                audience="startup operators and technical founders",
                voice="direct, practical, reflective",
                goals=("build trust", "share lessons", "attract early users"),
                topics=("AI agents", "product validation", "founder lessons", "automation"),
                follower_count=18500,
                posting_cadence="3 posts/week",
            ),
            Persona(
                name="Maya Rodriguez",
                role="B2B growth lead",
                audience="sales leaders and SaaS marketers",
                voice="clear, analytical, punchy",
                goals=("teach growth strategy", "start useful debate", "drive qualified leads"),
                topics=("go-to-market", "cold outreach", "positioning", "customer research"),
                follower_count=42000,
                posting_cadence="5 posts/week",
            ),
            Persona(
                name="Sam Chen",
                role="machine learning engineer",
                audience="engineers learning applied AI",
                voice="curious, technical, grounded",
                goals=("explain complex topics", "share build notes", "recruit collaborators"),
                topics=("LLM evaluation", "RL environments", "MLOps", "open-source models"),
                follower_count=12600,
                posting_cadence="2 posts/week",
            ),
            Persona(
                name="Elena Brooks",
                role="technical recruiter",
                audience="software engineers and hiring managers",
                voice="warm, specific, candid",
                goals=("build candidate trust", "explain hiring signals", "improve interview quality"),
                topics=("technical hiring", "interview prep", "candidate experience", "engineering careers"),
                follower_count=31000,
                posting_cadence="4 posts/week",
            ),
            Persona(
                name="Jordan Lee",
                role="startup sales lead",
                audience="founders and early sales teams",
                voice="practical, direct, field-tested",
                goals=("teach sales process", "share pipeline lessons", "build operator credibility"),
                topics=("founder-led sales", "discovery calls", "pipeline management", "customer objections"),
                follower_count=27500,
                posting_cadence="4 posts/week",
            ),
            Persona(
                name="Priya Nair",
                role="creator educator",
                audience="independent creators and newsletter writers",
                voice="clear, encouraging, tactical",
                goals=("teach content systems", "grow a useful audience", "share repeatable workflows"),
                topics=("audience building", "creator workflows", "content strategy", "newsletter growth"),
                follower_count=64000,
                posting_cadence="6 posts/week",
            ),
            Persona(
                name="Marcus Reed",
                role="career-switching student",
                audience="students, mentors, and junior professionals",
                voice="honest, curious, reflective",
                goals=("document learning", "find mentors", "share career lessons"),
                topics=("career growth", "portfolio projects", "networking", "learning in public"),
                follower_count=5400,
                posting_cadence="3 posts/week",
            ),
            Persona(
                name="Hannah Wu",
                role="people operations leader",
                audience="managers and HR teams",
                voice="calm, thoughtful, evidence-led",
                goals=("improve team culture", "teach leadership systems", "start useful discussion"),
                topics=("leadership", "team feedback", "manager training", "performance reviews"),
                follower_count=22000,
                posting_cadence="3 posts/week",
            ),
        )
        self.feed_authors = (
            ("Nadia Patel", "career coach"),
            ("Omar Lewis", "VC partner"),
            ("Grace Kim", "staff engineer"),
            ("Leo Martin", "sales director"),
            ("Tara Singh", "founder"),
            ("Ben Carter", "recruiter"),
            ("Ivy Ahmed", "creator strategist"),
            ("Mateo Rossi", "product manager"),
        )
        self.action_types: tuple[ActionType, ...] = ("post", "comment", "reply")

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.random.seed(seed)

    def make_scenario(self, action_type: ActionType | None = None) -> Scenario:
        persona = self.random.choice(self.personas)
        topic = self.random.choice(persona.topics)
        selected_action = action_type or self.random.choice(self.action_types)
        feed_topics = (topic, topic, self.random.choice(persona.topics))
        feed = tuple(self._make_feed_post(feed_topic) for feed_topic in feed_topics)
        instruction = self._instruction(selected_action, topic, persona)
        return Scenario(
            persona=persona,
            action_type=selected_action,
            topic=topic,
            feed=feed,
            instruction=instruction,
        )

    def estimate_engagement(self, text: str, scenario: Scenario) -> dict[str, float | int]:
        words = text.split()
        length = len(words)
        has_question = "?" in text
        topic_mentions = sum(1 for topic_word in scenario.topic.lower().split() if topic_word in text.lower())
        newline_count = text.count("\n")
        clear_length = 35 <= length <= 220
        first_line = text.strip().splitlines()[0] if text.strip() else ""
        feed_baseline = sum(post.engagement_rate for post in scenario.feed) / len(scenario.feed)
        topic_saturation = sum(post.topic == scenario.topic for post in scenario.feed) / len(scenario.feed)
        action_multiplier = {"post": 1.0, "comment": 0.42, "reply": 0.28}[scenario.action_type]

        base = 0.05
        base += 0.08 if clear_length else -0.03
        base += 0.06 if has_question else 0.0
        base += 0.08 if topic_mentions else 0.0
        base += 0.05 if 1 <= newline_count <= 8 else 0.0
        base += 0.05 if 6 <= len(first_line.split()) <= 18 else 0.0
        base += min(0.08, feed_baseline * 0.25)
        base -= 0.03 if topic_saturation > 0.8 else 0.0
        base += 0.02 if scenario.action_type in {"comment", "reply"} and has_question else 0.0
        base += self.random.uniform(-0.02, 0.04)
        rate = min(0.95, max(0.0, base))

        reach_floor = max(120, int(scenario.persona.follower_count * 0.025 * action_multiplier))
        reach_ceiling = max(reach_floor + 250, int(scenario.persona.follower_count * 0.16 * action_multiplier))
        impressions = self.random.randint(reach_floor, reach_ceiling)
        likes = int(impressions * rate * self.random.uniform(0.45, 0.7))
        comments = int(impressions * rate * self.random.uniform(0.08, 0.2))
        shares = int(impressions * rate * self.random.uniform(0.03, 0.12))
        saves = int(impressions * rate * self.random.uniform(0.05, 0.16))
        uncertainty = 0.035 if 25 <= length <= 220 and topic_mentions else 0.07
        low = max(0.0, rate - uncertainty)
        high = min(0.95, rate + uncertainty)

        return {
            "engagement_rate": round(rate, 4),
            "engagement_rate_low": round(low, 4),
            "engagement_rate_high": round(high, 4),
            "impressions": impressions,
            "likes": likes,
            "comments": comments,
            "shares": shares,
            "saves": saves,
            "feed_baseline_rate": round(feed_baseline, 4),
            "topic_saturation": round(topic_saturation, 4),
        }

    def _make_feed_post(self, topic: str) -> FeedPost:
        author, role = self.random.choice(self.feed_authors)
        templates = (
            "Most teams overcomplicate {topic}. The useful work is choosing one painful problem and measuring it honestly.",
            "A strong {topic} strategy is usually boring: talk to users, ship the smallest test, and keep receipts.",
            "I changed my mind about {topic}. The real edge is not speed, it is feedback quality.",
            "People want {topic} advice that sounds impressive. They need advice that survives contact with Monday morning.",
            "The best {topic} conversations start with one specific example instead of a broad opinion.",
            "A useful {topic} habit is writing down the decision before optimizing the process.",
            "Teams improve at {topic} when they separate signal from noise and review the evidence weekly.",
            "Good {topic} work creates a next step someone can actually take today.",
        )
        text = self.random.choice(templates).format(topic=topic)
        return FeedPost(
            author=author,
            role=role,
            topic=topic,
            text=text,
            engagement_rate=round(self.random.uniform(0.06, 0.28), 3),
            age_hours=self.random.randint(1, 72),
        )

    @staticmethod
    def _instruction(action_type: ActionType, topic: str, persona: Persona) -> str:
        if action_type == "post":
            return (
                f"Write a LinkedIn post about {topic} for {persona.audience}. "
                f"Use a {persona.voice} voice and make it useful enough to save."
            )
        if action_type == "comment":
            return (
                f"Write a thoughtful LinkedIn comment about {topic}. "
                "Add a useful angle instead of generic praise."
            )
        return (
            f"Write a concise reply in a LinkedIn thread about {topic}. "
            "Acknowledge the conversation and add one specific insight."
        )
