#!/usr/bin/env bash
set -euo pipefail
LINGBOT_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ALOHA_VLA_SERVER_ROOT="${ALOHA_VLA_SERVER_ROOT:-$LINGBOT_PROJECT}"
export PYTHONPATH="$LINGBOT_PROJECT:$ALOHA_VLA_SERVER_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${LINGBOT_CLIENT_PYTHON:-}" ]]; then
  PYTHON_BIN="$LINGBOT_CLIENT_PYTHON"
elif [[ -x "$LINGBOT_PROJECT/.venv/bin/python" ]]; then
  PYTHON_BIN="$LINGBOT_PROJECT/.venv/bin/python"
elif [[ -x "$LINGBOT_PROJECT/../lingbot-vla-v2/.venv/bin/python" ]]; then
  PYTHON_BIN="$LINGBOT_PROJECT/../lingbot-vla-v2/.venv/bin/python"
else
  PYTHON_BIN="$LINGBOT_PROJECT/../openpi/.venv/bin/python"
fi
cd "$LINGBOT_PROJECT"
exec "$PYTHON_BIN" -m lingbot_pillow_inference.training_client "$@"
