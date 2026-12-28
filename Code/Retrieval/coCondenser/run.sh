#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 || ! $1 =~ ^(smoke|full|without_ft)$ ]]; then
  echo "Usage: bash run.sh {smoke|full|without_ft} INPUT_DIR OUTPUT_DIR" >&2
  exit 2
fi
scripts=$(dirname "$(realpath "$0")")
COCONDENSER_INPUT=$(realpath -e "$2")
export COCONDENSER_INPUT
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
mkdir -p "$3"
cd "$3"
export HF_DATASETS_CACHE="$PWD/cache"
if [[ $1 == full ]]; then
  python "$scripts/preflight.py" > preflight.log
fi
python "$scripts/grid_search.py" "$1"
