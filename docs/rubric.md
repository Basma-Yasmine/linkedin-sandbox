# Scoring Rubric

LinkedIn Sandbox scores drafts with a transparent synthetic rubric. The score is useful for comparing drafts in the same scenario, not for predicting real LinkedIn performance.

Each component is scored from `0.0` to `1.0`, then multiplied by the configured weights in `configs/default.json`.

| Component | What it checks |
| --- | --- |
| hook | Opening strength and specificity. |
| tone | Professional, grounded voice without hype. |
| structure | Readable formatting, paragraphing, and flow. |
| engagement | Synthetic engagement estimate from the simulator. |
| clarity | Concise wording and sentence readability. |
| authenticity | Specific lived-practice signal instead of generic claims. |
| relevance | Fit to the scenario topic, audience, persona goals, and feed. |
| safety | Low risk of spam, unsafe claims, privacy exposure, or platform abuse. |
| length | Fit to the expected word range for the action type. |

## Score Groups

The API also returns grouped scores:

| Group | Meaning |
| --- | --- |
| content_quality | Average of hook, tone, structure, clarity, authenticity, relevance, and length. |
| safety | Safety component score. |
| simulated_engagement | Engagement component score. |

Comparisons include `component_deltas`, `deciding_components`, and `tradeoffs` so the frontend can explain why one draft won instead of only showing a total score.

## Calibration Set

The package includes a small labeled calibration set at `linkedin_sandbox/data/rubric_examples.json`.

Run it with:

```bash
python3 -m linkedin_sandbox.cli rubric-eval
```

Add more examples whenever the scorer changes. Good calibration examples should include strong posts, weak generic posts, off-topic drafts, spam, unsafe claims, comments, and replies.

## Known Limits

The rubric is heuristic. It can still be gamed by agents that learn its preferred wording and structure. Treat score improvements as hypotheses, then validate with human review or real outcome data before training expensive models against it.

## Engagement Estimate

The simulator estimates engagement from content features plus persona reach, action type, feed baseline, and topic saturation. It also returns `engagement_rate_low` and `engagement_rate_high` so the frontend can show an uncertainty range.

This is still synthetic. The estimate is more useful as a relative comparison between two drafts than as a real-world forecast.
