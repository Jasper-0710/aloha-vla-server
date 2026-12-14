#!/usr/bin/env bash
set -euo pipefail
exec ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=2 \
  -R "127.0.0.1:${ALOHA_VLA_ROBOT_PORT:-18000}:127.0.0.1:${ALOHA_VLA_LOCAL_PORT:-8000}" \
  "${PILLOW_ROBOT_SSH:-robot@192.168.2.251}"
