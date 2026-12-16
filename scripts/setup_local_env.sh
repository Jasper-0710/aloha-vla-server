#!/usr/bin/env bash
# Reproduce the tested Python 3.12 / Torch 2.8 environment using the saved wheel.
set -euo pipefail
LINGBOT_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINGBOT_ROOT="${LINGBOT_ROOT:-$LINGBOT_PROJECT/../lingbot-vla-v2}"
LINGBOT_FLASH_WHEEL="${LINGBOT_FLASH_WHEEL:-$LINGBOT_PROJECT/work/wheels/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl}"
test -f "$LINGBOT_ROOT/pyproject.toml"
test -f "$LINGBOT_FLASH_WHEEL"
printf '%s  %s\n' f25da18657a87fc83dc1bfb8b7751b82246e9db355510226b674fd437c34b5fb "$LINGBOT_FLASH_WHEEL" | sha256sum --check
export PYTHONNOUSERSITE=1
python_bin="$LINGBOT_PROJECT/.venv/bin/python"
if [[ $# == 1 && $1 == --conda ]]; then
  if [[ -z ${CONDA_PREFIX:-} || ${CONDA_DEFAULT_ENV:-} == base ]]; then
    echo 'Activate a dedicated Conda environment, e.g. conda activate lingbot-vla' >&2
    exit 2
  fi
  python_bin="$CONDA_PREFIX/bin/python"
  "$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Expected Python 3.12"'
elif [[ $# != 0 ]]; then
  echo 'Usage: bash scripts/setup_local_env.sh [--conda]' >&2
  exit 2
elif [[ ! -x "$python_bin" ]]; then
  uv venv --python 3.12 "$LINGBOT_PROJECT/.venv"
fi
uv pip install --python "$python_bin" \
  -r "$LINGBOT_PROJECT/requirements-local-inference.txt" wheel pip termcolor
lerobot='lerobot @ https://github.com/huggingface/lerobot/archive/refs/tags/v0.4.2.tar.gz'
archive="$LINGBOT_PROJECT/work/wheels/lerobot-0.4.2.tar.gz"
if [[ -f "$archive" ]]; then
  printf '%s  %s\n' 2ed4981213f0931e741df1dfc3986a36af2fe44db8540d723108c6fd2defc14b "$archive" | sha256sum --check
  lerobot="$archive"
fi
uv pip install --python "$python_bin" --no-deps "$lerobot" \
  numpydantic==1.9.0 "$LINGBOT_FLASH_WHEEL"
if [[ ${1:-} == --conda ]]; then
  # Keep both checkouts live without rewriting the upstream tracked .egg-info.
  site_dir="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  printf '%s\n' "$LINGBOT_PROJECT" "$LINGBOT_ROOT" > "$site_dir/aloha_lingbot.pth"
  # Some driver packages provide libcuda.so.1 but omit the link Triton needs.
  env_vars=(PYTHONNOUSERSITE=1 PYTHONPATH= ALOHA_VLA_GPU_PYTHON="$python_bin")
  driver=/lib/x86_64-linux-gnu/libcuda.so.1
  if [[ -f "$driver" && ! -e "${driver%.1}" && -z ${TRITON_LIBCUDA_PATH:-} ]]; then
    export TRITON_LIBCUDA_PATH="$CONDA_PREFIX/lib/lingbot-cuda"
    mkdir -p "$TRITON_LIBCUDA_PATH"
    if [[ ! -e "$TRITON_LIBCUDA_PATH/libcuda.so" ]]; then
      ln -s "$driver" "$TRITON_LIBCUDA_PATH/libcuda.so"
    fi
    env_vars+=(TRITON_LIBCUDA_PATH="$TRITON_LIBCUDA_PATH")
  fi
  conda env config vars set --prefix "$CONDA_PREFIX" "${env_vars[@]}"
  unset PYTHONPATH
else
  uv pip install --python "$python_bin" --no-deps --no-build-isolation \
    -e "$LINGBOT_ROOT" -e "$LINGBOT_PROJECT"
fi
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  "$python_bin" -B "$LINGBOT_PROJECT/scripts/check_local_runtime.py"
