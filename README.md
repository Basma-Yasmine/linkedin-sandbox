# LinkedIn Sandbox

[![CI](https://github.com/Basma-Yasmine/linkedin-sandbox/actions/workflows/ci.yml/badge.svg)](https://github.com/Basma-Yasmine/linkedin-sandbox/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

A lightweight reinforcement learning sandbox for testing LinkedIn-style content agents.

Write a post, get simulated engagement and a multi-dimension reward score — no real posting, no API key, no GPU. It exposes a Gymnasium-style API, simulates LinkedIn personas and feed context, scores generated posts/comments, and ships with baseline agents, a CLI, and a web frontend.

When you are ready to train with Qwen or another open-weight model, install the optional `llm` dependencies and plug in the Hugging Face adapter.

> **Not affiliated with or endorsed by LinkedIn.** All personas, feed posts, and engagement figures are synthetic and generated locally.

## What This Project Does

LinkedIn Sandbox is a safe practice environment for content agents. Instead of posting to real LinkedIn, it creates fake LinkedIn situations and checks how well an agent responds.

The core flow is:

```text
scenario -> post/comment/reply -> simulated engagement -> reward score
```

- `scenario`: fake persona, audience, topic, instruction, and feed context.
- `post/comment/reply`: content written by a baseline agent or by you in the frontend.
- `simulated engagement`: predicted impressions, likes, comments, shares, saves, and engagement rate.
- `reward score`: a combined rating for hook, tone, structure, clarity, authenticity, relevance, safety, length, and engagement, with confidence and safety diagnostics.

The purpose is to test and improve content-generation agents before connecting a real model or doing expensive RL training.

## Quick Start

```bash
python3 -m linkedin_sandbox.cli demo
```

## Docker Quick Start

Run the full sandbox flow in a container:

```bash
docker compose up --build
```

The default container startup runs `inspect`, `demo`, `evaluate`, `train`, rubric evaluation, and the unit tests, then serves the interactive frontend at:

```text
http://localhost:8000
```

Run one CLI command inside the container:

```bash
docker compose run --rm linkedin-sandbox inspect --count 3
docker compose run --rm linkedin-sandbox evaluate --agent template --episodes 5
docker compose run --rm linkedin-sandbox train --episodes 25 --output runs/bandit_policy.json
```

Serve only the interactive frontend/API:

```bash
LINKEDIN_SANDBOX_MODE=frontend docker compose up --build
```

The frontend lives in `frontend/` and is plain HTML, CSS, and JavaScript. It calls the Python API served by `linkedin_sandbox.server`.

Frontend API flow:

```text
GET /api/scenario -> creates persona, topic, instruction, and feed context
POST /api/score -> scores your content against that scenario
POST /api/compare -> scores Draft A and Draft B against the same scenario
POST /api/generate -> loads a template draft or optional OpenAI draft
GET /api/history -> returns recent profile history and summary stats
GET /api/history/export -> exports all history for one profile
DELETE /api/history -> deletes one record or clears one profile
```

Optional OpenAI draft generation:

```bash
OPENAI_API_KEY=your_api_key docker compose up --build
```

Or put the key in `.env` or `configs/.env`:

```env
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-5.2
```

You can override the model too:

```bash
OPENAI_API_KEY=your_api_key OPENAI_MODEL=gpt-5.2 docker compose up --build
```

Never paste the API key into the frontend. Keep it in your shell environment or a local `.env` file that is not committed.

Profile history is stored locally in SQLite at `runs/sandbox_history.sqlite3`. If an older `runs/sandbox_history.json` file exists, it is imported once into SQLite when history is first used. Profiles are lightweight workspace labels, not production authentication.

Inspect fake scenarios, agent output, reward breakdown, and engagement:

```bash
python3 -m linkedin_sandbox.cli inspect --count 3
```

Run the whole project flow in one command:

```bash
python3 -m linkedin_sandbox.cli run-all
```

Evaluate the scoring rubric against labeled calibration examples:

```bash
python3 -m linkedin_sandbox.cli rubric-eval
```

Run tests with the standard library:

```bash
python3 -m unittest discover -s tests
```

Evaluate an agent:

```bash
python3 -m linkedin_sandbox.cli evaluate --agent template --episodes 5
```

Train the dependency-free template bandit:

```bash
python3 -m linkedin_sandbox.cli train --episodes 25 --output runs/bandit_policy.json
```

## Core Loop

```python
from linkedin_sandbox import LinkedInEnv, TemplateAgent

env = LinkedInEnv()
agent = TemplateAgent()

obs, info = env.reset()
done = False

while not done:
    action = agent.act(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    print(reward, info["reward_breakdown"])
```

## Project Concepts

- `LinkedInEnv`: Gymnasium-style environment with `reset`, `step`, and `render`.
- `FeedSimulator`: creates fake personas, feed posts, scenarios, engagement estimates, and engagement uncertainty ranges.
- `RewardScorer`: scores hook strength, tone, structure, relevance, safety, and predicted engagement.
- `rubric-eval`: checks the scorer against packaged labeled examples.
- `TemplateAgent`: deterministic baseline agent for testing the sandbox.
- `RandomAgent`: simple exploration baseline.
- `HuggingFaceAgent`: optional local LLM adapter for Qwen-style models.
- `evaluate_agent`: offline evaluation across repeated simulated episodes.
- `train_bandit_policy`: small epsilon-greedy trainer that validates the RL loop.

## Suggested Model Path

Start with the included agents until the environment and reward function feel right. Then:

```bash
python3 -m pip install -e ".[llm,gym,dev]"
```

Use an open-weight model such as Qwen through `HuggingFaceAgent`. Keep RL training separate from the environment at first; the sandbox should be stable before expensive training begins.

## Configuration, Limits, and Safety

Runtime defaults live in `configs/default.json`, including max steps, seed, reward weights, scenario limits, body-size limits, and history retention.

The server now defaults to `127.0.0.1` when launched directly. Docker sets `HOST=0.0.0.0` so port mapping works inside the container.

Scores are synthetic. Use them for draft-to-draft comparison inside the same scenario, not as a guarantee of real LinkedIn performance. The scorer returns component diagnostics, score groups, confidence, safety warnings, and winner deltas through the API and frontend.

See `docs/rubric.md` and `docs/roadmap.md` for the scoring rubric, known limits, and next development path.

## License

MIT — see [LICENSE](LICENSE).
