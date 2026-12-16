#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="${LINGBOT_ROOT:-$project/../lingbot-vla-v2}"
python_bin="${ALOHA_VLA_GPU_PYTHON:-${LINGBOT_PYTHON:-}}"
if [[ -z "$python_bin" ]]; then
  python_bin=python3
  candidates=("$project/.venv/bin/python" "$root/.venv/bin/python"
              "$HOME/anaconda3/envs/lingbot-vla/bin/python")
  # The existing ALOHA environment also has a compatible video decoder.
  for arg in "$@"; do
    if [[ $arg == --demo || $arg == --demo=* ]]; then
      candidates+=("$HOME/anaconda3/envs/flash-aloha-act/bin/python")
      break
    fi
  done
  for candidate in "${candidates[@]}"; do
    if [[ -x "$candidate" ]]; then python_bin="$candidate"; break; fi
  done
fi
# An explicitly selected interpreter can run without `conda activate`.
cuda_link="${python_bin%/bin/*}/lib/lingbot-cuda"
if [[ -e "$cuda_link/libcuda.so" ]]; then
  export TRITON_LIBCUDA_PATH="${TRITON_LIBCUDA_PATH:-$cuda_link}"
fi
export PYTHONPATH="$project:$root${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${LINGBOT_GPU:-0}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
exec "$python_bin" -u -B -m linbot_vla_server "$@"
