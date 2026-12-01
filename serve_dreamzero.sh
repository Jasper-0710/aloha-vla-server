#!/usr/bin/env bash
# Use the active DreamZero environment, or --python /path/to/python. No user exports needed.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin=''
args=()
while (($#)); do
  case "$1" in
    --python)
      if (($# < 2)) || [[ -z "$2" || "$2" == --* ]]; then
        echo '启动失败：--python 后面需要 Python 解释器路径。' >&2
        exit 2
      fi
      python_bin="$2"
      shift 2
      ;;
    *) args+=("$1"); shift ;;
  esac
done
if [[ -z "$python_bin" ]]; then
  if command -v python >/dev/null 2>&1; then
    python_bin="$(command -v python)"
  elif command -v python3 >/dev/null 2>&1; then
    python_bin="$(command -v python3)"
  else
    echo '启动失败：找不到 Python；先激活 DreamZero 环境或传 --python /path/to/python。' >&2
    exit 2
  fi
fi
if ! command -v "$python_bin" >/dev/null 2>&1; then
  echo "启动失败：找不到解释器 $python_bin" >&2
  exit 2
fi
cd -- "$SCRIPT_DIR"
exec "$python_bin" -u -B -m aloha_vla_server.dreamzero_server "${args[@]}"
