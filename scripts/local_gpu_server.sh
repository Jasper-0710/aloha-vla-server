#!/usr/bin/env bash
set -euo pipefail
LINGBOT_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINGBOT_LOCAL_CHECKPOINT="${LINGBOT_CHECKPOINT:-$LINGBOT_PROJECT/models/global_step_6000/hf_ckpt}"
"$LINGBOT_PROJECT/.venv/bin/python" "$LINGBOT_PROJECT/scripts/verify_checkpoint.py" "$LINGBOT_LOCAL_CHECKPOINT"
exec bash "$LINGBOT_PROJECT/scripts/gpu_server.sh" \
  --checkpoint "$LINGBOT_LOCAL_CHECKPOINT" --bind 127.0.0.1 --port 8000 \
  --precision bf16 --num-steps 10 --memory-fraction 0.9 "$@"
