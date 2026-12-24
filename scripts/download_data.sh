#!/usr/bin/env bash
# Mengunduh dataset ESC-50 dan bobot pretrained EfficientAT (mn04, mn10) dari GitHub.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data weights
if [ ! -d data/ESC-50-master ]; then
  curl -L -o data/esc50.zip https://github.com/karolpiczak/ESC-50/archive/master.zip
  unzip -q data/esc50.zip -d data && rm data/esc50.zip
fi
BASE=https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1
for f in mn04_as_mAP_432.pt mn10_as_mAP_471.pt; do
  [ -f "weights/$f" ] || curl -L -o "weights/$f" "$BASE/$f"
done
echo "Selesai: data/ESC-50-master dan weights/ siap."
