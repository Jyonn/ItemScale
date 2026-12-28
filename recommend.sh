#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
model=${1:?provide rqvae-coll or atomic}
case "$model" in
  rqvae-coll|atomic) ;;
  *) exit 2 ;;
esac
out=runs/llama3-rec
mkdir -p "$out"
for dataset in mind beauty; do
  .venv/bin/python -u run.py "$dataset" --models "$model" --out "$out"
done
echo "Finished $model"
