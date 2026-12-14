#!/usr/bin/env bash
set -euo pipefail
LINGBOT_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$LINGBOT_PROJECT/serve_lingbot.sh" "$@"
