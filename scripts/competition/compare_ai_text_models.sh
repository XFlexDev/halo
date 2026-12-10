#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:?pass the model or adapter repository as the first argument}"
SEED="${2:-20261209}"
OUTPUT="${3:-/tmp/kilogram-ai-text-eval.json}"
DATASET="${DATASET:-KreatixLabs/kilogram-halo-ai-text}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.5-9B}"
BASE_OUTPUT="${OUTPUT%.json}.base.json"
TRAINED_OUTPUT="${OUTPUT%.json}.trained.json"

DATASET="$DATASET" bash scripts/competition/evaluate_model.sh "$BASE_MODEL" "$SEED" "$BASE_OUTPUT"

DATASET="$DATASET" bash scripts/competition/evaluate_model.sh "$MODEL" "$SEED" "$TRAINED_OUTPUT"

python - "$BASE_OUTPUT" "$TRAINED_OUTPUT" "$OUTPUT" <<'PY'
import json
import sys

base = json.load(open(sys.argv[1]))
trained = json.load(open(sys.argv[2]))
base_overall = base.get("overall", base)
trained_overall = trained.get("overall", trained)
combined = {
    "base_model": base,
    "trained_model": trained,
    "delta": {
        key: trained_overall[key] - base_overall[key]
        for key in ("accuracy", "balanced_accuracy", "f1_machine", "mcc", "auroc", "fpr_at_90_machine_recall")
        if isinstance(base_overall.get(key), (int, float)) and isinstance(trained_overall.get(key), (int, float))
    },
}
with open(sys.argv[3], "w") as handle:
    json.dump(combined, handle, indent=2)
    handle.write("\n")
print(json.dumps({"base_auroc": base_overall.get("auroc"), "trained_auroc": trained_overall.get("auroc")}, indent=2))
PY
