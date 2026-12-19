#!/usr/bin/env bash
# One-command setup for Linux/macOS: virtualenv, dependencies, .env with random secrets, tests.
# Usage: ./scripts/setup.sh            (add --gguf to also install llama-cpp-python for GGUF models)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required"'

[ -d .venv ] || "$PY" -m venv .venv
. .venv/bin/activate
python -m pip install -q --upgrade pip
pip install -q -r requirements-dev.txt
if [ "${1:-}" = "--gguf" ]; then
  pip install -q -r requirements-gguf.txt
fi

if [ ! -f .env ]; then
  secret() { python -c 'import secrets; print(secrets.token_urlsafe(32))'; }
  sed -e "s|^SESSION_SECRET=.*|SESSION_SECRET=$(secret)|" \
      -e "s|^ADMIN_TOKEN=.*|ADMIN_TOKEN=$(secret)|" .env.example > .env
  echo "Created .env with random SESSION_SECRET and ADMIN_TOKEN (keep it private)."
else
  echo ".env already exists: left unchanged."
fi

python -m pytest -q -p no:warnings
echo
echo "Setup complete. Start the server with:"
echo "  ./scripts/run.sh"
echo "Then open http://localhost:8000/demo"
