#!/usr/bin/env bash
set -euo pipefail
data_root="${ITEMSCALE_DATA:-$HOME/Data}"
mkdir -p "$data_root"
cd "$data_root"
fetch() {
  mkdir -p "$(dirname "$2")"
  if [[ ! -s "$2" ]]; then
    curl -fsSL --retry 3 "$1" -o "$2.part"
    mv "$2.part" "$2"
  fi
}
for file in train/{behaviors,news}.tsv dev/{behaviors,news}.tsv; do
  fetch "https://huggingface.co/datasets/huyva/MIND-small/resolve/main/$file?download=true" "MIND/$file"
done
for file in reviews_Beauty_5 meta_Beauty; do
  fetch "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/$file.json.gz" "Amazon/$file.json.gz"
done
for file in config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt; do
  fetch "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/$file" "MiniLM/$file"
done
