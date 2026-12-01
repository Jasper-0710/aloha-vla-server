#!/usr/bin/env bash
set -euo pipefail

server_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
gpu_python="${ALOHA_VLA_GPU_PYTHON:-/home/ubuntu/anaconda3/envs/flash-aloha-act/bin/python}"
if [[ -z ${ALOHA_VLA_GPU_PYTHON:-} && ! -x "$gpu_python" ]]; then
    gpu_python=python3
fi
export PYTHONPATH="$server_root${PYTHONPATH:+:$PYTHONPATH}"
exec "$gpu_python" -B -m aloha_vla_server "$@"



