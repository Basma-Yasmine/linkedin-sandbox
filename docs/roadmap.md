# Roadmap

## Foundation

- Keep runtime defaults in `configs/default.json`.
- Keep scenario scoring deterministic for the same seed, scenario, and content.
- Keep generated files, SQLite history, and secrets out of source control.
- Run unit tests and rubric evaluation in CI.

## Simulator

- Add audience size, persona history, posting cadence, and topic saturation.
- Split content quality from engagement prediction.
- Model uncertainty explicitly instead of presenting one synthetic number as truth.

## Reward Model

- Expand the labeled calibration set.
- Compare heuristic scores with human scores and optional model-judge scores.
- Add adversarial examples that try to exploit rubric wording.

## Product

- Add richer draft explanations, exports, and history management.
- Add richer history filters by action type, topic, score range, and date.
- Add scenario presets for different audiences and content goals.
- Add import/export for calibration examples.

## Training

- Keep template bandits as a smoke test.
- Add offline policy evaluation before connecting open-weight model training.
- Avoid expensive RL until the reward function is stable and calibrated.
