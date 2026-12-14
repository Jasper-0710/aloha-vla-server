#!/usr/bin/env bash
# Original training weights, shared server environment, standard HTTP only.
set -euo pipefail
LINGBOT_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINGBOT_ROOT="${LINGBOT_ROOT:-$LINGBOT_PROJECT/../lingbot-vla-v2}"
export LINGBOT_ROOT
export LINGBOT_PYTHON="${LINGBOT_PYTHON:-$LINGBOT_ROOT/.venv/bin/python}"
exec bash "$LINGBOT_PROJECT/serve_lingbot.sh" \
  --checkpoint "$LINGBOT_ROOT/outputs/aloha_flip_pillow_all_v1_8gpu/checkpoints/global_step_6000/hf_ckpt" \
  --precision fp32 --num-steps 10 --port 8000 "$@"
