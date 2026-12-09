"""Summarize repeated Kilogram evaluation JSON files."""

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = ["accuracy", "balanced_accuracy", "f1_machine", "mcc", "auroc", "fpr_at_90_machine_recall"]


def load_overalls(paths: list[Path]) -> list[dict]:
    return [json.loads(path.read_text())["overall"] for path in paths]


def summarize(overalls: list[dict]) -> dict:
    result = {"repeats": len(overalls)}
    for metric in METRICS:
        values = [row[metric] for row in overalls if row.get(metric) is not None]
        if not values:
            continue
        result[metric] = {
            "mean": float(np.mean(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "std": float(np.std(values)),
            "values": [float(value) for value in values],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("evals", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(summarize(load_overalls(args.evals)), indent=2))


if __name__ == "__main__":
    main()
