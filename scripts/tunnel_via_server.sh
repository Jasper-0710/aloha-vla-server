#!/usr/bin/env bash
# Run on the computer that can reach both the inference server and the robot.
# HTTP bytes are forwarded unchanged; no cameras, drivers or commands are run.
set -euo pipefail
PILLOW_SERVER_SSH="${PILLOW_SERVER_SSH:-omnisky@192.168.2.54}"
PILLOW_ROBOT_SSH="${PILLOW_ROBOT_SSH:-robot@192.168.3.51}"
ALOHA_VLA_LOCAL_PORT="${ALOHA_VLA_LOCAL_PORT:-18080}"
ALOHA_VLA_SERVER_PORT="${ALOHA_VLA_SERVER_PORT:-8000}"
ALOHA_VLA_ROBOT_PORT="${ALOHA_VLA_ROBOT_PORT:-18001}"
for value in "$ALOHA_VLA_LOCAL_PORT" "$ALOHA_VLA_SERVER_PORT" "$ALOHA_VLA_ROBOT_PORT"; do
  if [[ ! "$value" =~ ^[0-9]+$ ]] || (( 10#$value < 1 || 10#$value > 65535 )); then
    echo "Tunnel ports must be integers in 1..65535" >&2
    exit 2
  fi
done
TUNNEL_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pillow-server-tunnel.XXXXXXXX")"
TUNNEL_SOCKET="$TUNNEL_DIR/control"
cleanup() {
  ssh -S "$TUNNEL_SOCKET" -O exit "$PILLOW_SERVER_SSH" >/dev/null 2>&1 || true
  rm -f "$TUNNEL_SOCKET"
  rmdir "$TUNNEL_DIR" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Forwarding local 127.0.0.1:$ALOHA_VLA_LOCAL_PORT to $PILLOW_SERVER_SSH:127.0.0.1:$ALOHA_VLA_SERVER_PORT"
ssh -M -S "$TUNNEL_SOCKET" -fNT \
  -o ControlPersist=no -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=5 -o ServerAliveCountMax=2 \
  -L "127.0.0.1:$ALOHA_VLA_LOCAL_PORT:127.0.0.1:$ALOHA_VLA_SERVER_PORT" \
  "$PILLOW_SERVER_SSH"
echo "Opening robot reverse tunnel. Once SSH connects, use http://127.0.0.1:$ALOHA_VLA_ROBOT_PORT on the robot."
echo "Keep this terminal open; Ctrl+C closes both tunnel connections."
ssh -NT -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=5 -o ServerAliveCountMax=2 \
  -R "127.0.0.1:$ALOHA_VLA_ROBOT_PORT:127.0.0.1:$ALOHA_VLA_LOCAL_PORT" \
  "$PILLOW_ROBOT_SSH"
