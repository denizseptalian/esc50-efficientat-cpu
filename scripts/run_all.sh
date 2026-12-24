#!/usr/bin/env bash
# Menjalankan cross-validation 5 fold untuk ketiga model secara berurutan di CPU.
# Fold 5 dijalankan lebih dulu agar hasil awal cepat tersedia.
set -euo pipefail
cd "$(dirname "$0")/.."
THREADS="${THREADS:-4}"
for fold in 5 1 2 3 4; do
  for model in mn04 mn10 cnn; do
    if [ -f "results/runs/${model}_fold${fold}.json" ]; then
      echo "lewati ${model} fold ${fold} (sudah ada)"; continue
    fi
    python -m src.train --model "$model" --fold "$fold" --threads "$THREADS"
  done
done
