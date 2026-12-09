"""Evaluate a Kilogram AI-text sequence classifier."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset, load_from_disk
from huggingface_hub import hf_hub_download
from peft import AutoPeftModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_tokenizer(model_path: str):
    try:
        return AutoTokenizer.from_pretrained(model_path)
    except Exception as first_error:
        try:
            if Path(model_path).exists():
                adapter_config = json.loads((Path(model_path) / "adapter_config.json").read_text())
            else:
                config_path = hf_hub_download(model_path, "adapter_config.json")
                adapter_config = json.loads(Path(config_path).read_text())
            base_model = adapter_config.get("base_model_name_or_path")
            if base_model:
                return AutoTokenizer.from_pretrained(base_model)
        except Exception:
            pass
        raise first_error


def record_pad_token_id(config, token_id: int) -> None:
    levels = [config]
    get_text_config = getattr(config, "get_text_config", None)
    if get_text_config is not None:
        text_config = get_text_config()
        if text_config is not config:
            levels.append(text_config)
    for level in levels:
        level.pad_token_id = token_id


def positive_class_index(config) -> int:
    label2id = getattr(config, "label2id", {}) or {}
    for key in ("1", "machine", "machine-generated", "ai"):
        if key in label2id:
            return int(label2id[key])
    return 1


def batched_indices(length: int, batch_size: int):
    for start in range(0, length, batch_size):
        yield start, min(length, start + batch_size)


def score_model(model, tokenizer, rows, batch_size: int, max_length: int, device: torch.device) -> np.ndarray:
    positive_index = positive_class_index(model.config)
    order = sorted(range(len(rows)), key=lambda index: len(rows[index]["text"]))
    ordered_scores = []
    model.eval()
    with torch.no_grad():
        for start, end in batched_indices(len(order), batch_size):
            batch = [rows[index] for index in order[start:end]]
            encoded = tokenizer(
                [row["text"] for row in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            probabilities = torch.softmax(logits.float(), dim=-1)
            ordered_scores.extend(probabilities[:, positive_index].cpu().numpy().tolist())
    scores = np.empty(len(rows), dtype=np.float64)
    scores[np.asarray(order, dtype=int)] = np.asarray(ordered_scores, dtype=np.float64)
    return scores


def metric_block(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    machine_true = (labels == 1).astype(int)
    machine_pred = (scores >= threshold).astype(int)
    both_classes = len(np.unique(machine_true)) == 2
    result = {
        "rows": int(len(labels)),
        "machine_rows": int(machine_true.sum()),
        "human_rows": int((1 - machine_true).sum()),
        "accuracy": float(accuracy_score(machine_true, machine_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(machine_true, machine_pred)) if both_classes else None,
        "f1_machine": float(f1_score(machine_true, machine_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(machine_true, machine_pred)) if both_classes else None,
    }
    if both_classes:
        result["auroc"] = float(roc_auc_score(machine_true, scores))
        fpr, tpr, _ = roc_curve(machine_true, scores)
        result["fpr_at_90_machine_recall"] = float(np.interp(0.9, tpr, fpr)) if tpr.max() >= 0.9 else None
    else:
        result["auroc"] = None
        result["fpr_at_90_machine_recall"] = None
    return result


def grouped_metrics(rows, scores: np.ndarray, threshold: float) -> dict:
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[f"eval_group:{row['eval_group']}"].append(index)
        groups[f"generator_family:{row['generator_family']}"].append(index)
    result = {}
    for name, indices in sorted(groups.items()):
        picked = np.asarray(indices, dtype=int)
        result[name] = metric_block(labels[picked], scores[picked], threshold)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if Path(args.dataset).exists():
        dataset = load_from_disk(args.dataset)[args.split]
    else:
        dataset = load_dataset(args.dataset)[args.split]
    tokenizer = load_tokenizer(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoPeftModelForSequenceClassification.from_pretrained(args.model).to(device)
    except Exception:
        model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device)
    record_pad_token_id(model.config, tokenizer.pad_token_id)
    rows = dataset.to_list()
    if args.max_rows is not None:
        rows = rows[: args.max_rows]
    scores = score_model(model, tokenizer, rows, args.batch_size, args.max_length, device)
    labels = np.asarray([row["label"] for row in rows], dtype=int)

    result = {
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "seed": args.seed,
        "threshold": args.threshold,
        "positive_class": "machine-generated",
        "overall": metric_block(labels, scores, args.threshold),
        "groups": grouped_metrics(rows, scores, args.threshold),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    if args.predictions:
        predictions = Path(args.predictions)
        predictions.parent.mkdir(parents=True, exist_ok=True)
        with predictions.open("w") as target:
            for row, score in zip(rows, scores, strict=True):
                target.write(
                    json.dumps(
                        {
                            "sha256": row["sha256"],
                            "label": row["label"],
                            "machine_score": float(score),
                            "eval_group": row["eval_group"],
                            "generator_family": row["generator_family"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
