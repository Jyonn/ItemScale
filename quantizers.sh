#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=3
kind=${1:?pqvae or rqvae}
for recipe in sinkhorn ema-reset; do
  for dataset in mind beauty; do
    while [[ ! -s cache/$dataset/llama3/embedding.json ]]; do
      if grep -q Traceback llama.log; then echo "Embedding failed"; exit 1; fi
      sleep 5
    done
    .venv/bin/python -u train_codes.py "$dataset" "$kind" "$recipe"
  done
done
