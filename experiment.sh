#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
bash download.sh
repo="$PWD"
(cd "${ITEMSCALE_DATA:-$HOME/Data}" && sha256sum -c "$repo/SHA256SUMS")
python test_itemscale.py
python prepare.py
for dataset in mind beauty; do
  python encode.py "$dataset"
  python -u run.py "$dataset"
  python report.py "$dataset"
done
