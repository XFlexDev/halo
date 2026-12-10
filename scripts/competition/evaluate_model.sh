#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:?pass the model or adapter repository as the first argument}"
SEED="${2:-20261209}"
OUTPUT="${3:-/tmp/kilogram-ai-text-eval.json}"
DATASET="${DATASET:-KreatixLabs/kilogram-halo-ai-text}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.5-9B}"
BASE_OUTPUT="${OUTPUT%.json}.base.json"
TRAINED_OUTPUT="${OUTPUT%.json}.trained.json"

python scripts/competition/eval_ai_text_detector.py \
  --model "$BASE_MODEL" \
  --dataset "$DATASET" \
  --split test \
  --output "$BASE_OUTPUT" \
  --batch-size 16 \
  --max-length 1024 \
  --seed "$SEED"

python scripts/competition/eval_ai_text_detector.py \
  --model "$MODEL" \
  --dataset "$DATASET" \
  --split test \
  --output "$TRAINED_OUTPUT" \
  --batch-size 16 \
  --max-length 1024 \
  --seed "$SEED"

python - "$BASE_OUTPUT" "$TRAINED_OUTPUT" "$OUTPUT" <<'PY'
import json
import sys

base = json.load(open(sys.argv[1]))
trained = json.load(open(sys.argv[2]))
combined = {
    "base_model": base,
    "trained_model": trained,
    "delta": {
        key: trained[key] - base[key]
        for key in ("accuracy", "balanced_accuracy", "f1_machine", "mcc", "auroc", "fpr_at_90_machine_recall")
        if isinstance(base.get(key), (int, float)) and isinstance(trained.get(key), (int, float))
    },
}
with open(sys.argv[3], "w") as handle:
    json.dump(combined, handle, indent=2)
    handle.write("\n")
print(json.dumps({"base_auroc": base.get("auroc"), "trained_auroc": trained.get("auroc")}, indent=2))
PY
