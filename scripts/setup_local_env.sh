#!/usr/bin/env bash
# Reproduce the tested Python 3.12 / Torch 2.8 environment using the saved wheel.
set -euo pipefail
LINGBOT_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINGBOT_ROOT="${LINGBOT_ROOT:-$LINGBOT_PROJECT/../lingbot-vla-v2}"
LINGBOT_FLASH_WHEEL="${LINGBOT_FLASH_WHEEL:-$LINGBOT_PROJECT/work/wheels/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl}"
test -f "$LINGBOT_ROOT/pyproject.toml"
test -f "$LINGBOT_FLASH_WHEEL"
printf '%s  %s\n' f25da18657a87fc83dc1bfb8b7751b82246e9db355510226b674fd437c34b5fb "$LINGBOT_FLASH_WHEEL" | sha256sum --check
if [[ ! -x "$LINGBOT_PROJECT/.venv/bin/python" ]]; then
  uv venv --python 3.12 "$LINGBOT_PROJECT/.venv"
fi
uv pip install --python "$LINGBOT_PROJECT/.venv/bin/python" \
  -r "$LINGBOT_PROJECT/requirements-local-inference.txt" wheel pip termcolor
uv pip install --python "$LINGBOT_PROJECT/.venv/bin/python" --no-deps \
  'lerobot @ https://github.com/huggingface/lerobot/archive/refs/tags/v0.4.2.tar.gz' \
  numpydantic==1.9.0 "$LINGBOT_FLASH_WHEEL"
uv pip install --python "$LINGBOT_PROJECT/.venv/bin/python" --no-deps --no-build-isolation \
  -e "$LINGBOT_ROOT" -e "$LINGBOT_PROJECT"
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  "$LINGBOT_PROJECT/.venv/bin/python" "$LINGBOT_PROJECT/scripts/check_local_runtime.py"
