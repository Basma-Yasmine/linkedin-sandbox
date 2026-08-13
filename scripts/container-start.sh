#!/usr/bin/env sh
set -eu

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MODE="${LINKEDIN_SANDBOX_MODE:-all}"

run_cli() {
    python -m linkedin_sandbox.cli "$@"
}

run_all() {
    run_cli run-all \
        --agent "${LINKEDIN_SANDBOX_AGENT:-template}" \
        --seed "${LINKEDIN_SANDBOX_SEED:-42}" \
        --steps "${LINKEDIN_SANDBOX_STEPS:-3}" \
        --episodes "${LINKEDIN_SANDBOX_EPISODES:-5}" \
        --train-episodes "${LINKEDIN_SANDBOX_TRAIN_EPISODES:-10}" \
        --output "${LINKEDIN_SANDBOX_OUTPUT:-runs/bandit_policy.json}"
}

if [ "$#" -gt 0 ]; then
    exec python -m linkedin_sandbox.cli "$@"
fi

case "$MODE" in
    all)
        run_all
        exec python -m linkedin_sandbox.server --host "$HOST" --port "$PORT"
        ;;
    frontend)
        exec python -m linkedin_sandbox.server --host "$HOST" --port "$PORT"
        ;;
    run-all)
        run_all
        ;;
    tests)
        exec python -m unittest discover -s tests
        ;;
    demo|inspect|evaluate|train|rubric-eval)
        exec python -m linkedin_sandbox.cli "$MODE"
        ;;
    *)
        echo "Unknown LINKEDIN_SANDBOX_MODE: $MODE" >&2
        echo "Use one of: all, frontend, run-all, tests, demo, inspect, evaluate, train, rubric-eval." >&2
        exit 2
        ;;
esac
