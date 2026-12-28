#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
mkdir -p runs/four
for model in "$@"; do
  (
    flock -n 9
    .venv/bin/python -u multitask.py "$model" mind beauty
  ) 9>"runs/four/$model.lock" >"runs/four/$model.log" 2>&1
done
