#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:?pass the model or adapter repository as the first argument}"
SEED="${2:-20261209}"
OUTPUT="${3:-/tmp/kilogram-ai-text-eval.json}"
DATASET="${DATASET:-KreatixLabs/kilogram-halo-ai-text}"

python scripts/competition/eval_ai_text_detector.py \
  --model "$MODEL" \
  --dataset "$DATASET" \
  --split test \
  --output "$OUTPUT" \
  --batch-size 16 \
  --max-length 1024 \
  --seed "$SEED"
