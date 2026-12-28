#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
model=${1:?provide rqvae-loss, rqvae-coll or atomic}
case "$model" in
  rqvae-loss|rqvae-coll|atomic) ;;
  *) exit 2 ;;
esac
out=runs/llama3-rec
mkdir -p "$out"
shift
if [ "$#" -eq 0 ]; then set -- mind beauty; fi
for dataset in "$@"; do
  .venv/bin/python -u run.py "$dataset" --models "$model" --out "$out"
done
echo "Finished $model"
