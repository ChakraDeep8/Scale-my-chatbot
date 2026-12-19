#!/usr/bin/env bash
# Start the chatbot server on Linux/macOS, loading variables from .env.
cd "$(dirname "$0")/.."
. .venv/bin/activate
if [ -f .env ]; then set -a; . ./.env; set +a; fi
exec uvicorn chatbot.api:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
