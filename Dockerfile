FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    LINKEDIN_SANDBOX_MODE=all

WORKDIR /app

COPY pyproject.toml README.md ./
COPY linkedin_sandbox ./linkedin_sandbox
COPY tests ./tests
COPY configs ./configs
COPY examples ./examples
COPY frontend ./frontend
COPY scripts ./scripts

RUN chmod +x scripts/container-start.sh

EXPOSE 8000

ENTRYPOINT ["./scripts/container-start.sh"]
