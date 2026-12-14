#!/usr/bin/env bash
# Run on the inference server; the robot connects directly, without SSH.
set -euo pipefail
LINGBOT_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINGBOT_ROOT="${LINGBOT_ROOT:-$LINGBOT_PROJECT/../lingbot-vla-v2}"
LINGBOT_PYTHON="${LINGBOT_PYTHON:-$LINGBOT_ROOT/.venv/bin/python}"
export PYTHONPATH="$LINGBOT_PROJECT${PYTHONPATH:+:$PYTHONPATH}"
exec "$LINGBOT_PYTHON" -B -m lingbot_pillow_inference.tcp_relay \
  --bind "${ALOHA_RELAY_BIND:-192.168.2.54}" \
  --port "${ALOHA_RELAY_PORT:-18001}" \
  --target-port "${ALOHA_VLA_LOCAL_PORT:-8000}" \
  --allow-client "${PILLOW_ROBOT_IP:-192.168.10.40}" \
  --allow-client "${ALOHA_RELAY_BIND:-192.168.2.54}" "$@"
