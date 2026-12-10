"""Publish the Kilogram Halo dataset and trained adapter to Hugging Face."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from datasets import load_from_disk
from huggingface_hub import HfApi

DATASET_REPO = "KreatixLabs/kilogram-halo-ai-text"
MODEL_REPO = "KreatixLabs/kilogram-text-qwen3.5-9b-halo"
TRAINVAL_DATASET_REPO = "KreatixLabs/kilogram-halo-ai-text-trainval"


def dataset_card(report: dict, dataset=None) -> str:
    rows = report.get("rows", {})
    if dataset is not None:
        rows = {split: len(dataset[split]) for split in dataset}
    labels = report.get("label_semantics", {})
    split_order = [split for split in ("train", "validation", "test") if split in rows]
    split_order.extend(sorted(split for split in rows if split not in split_order))
    split_lines = "\n".join(f"- {split}: {rows.get(split, 'unknown')} rows" for split in split_order)
    if "test" in rows:
        split_note = "Validation rows come only from the training pool and are used for checkpoint selection. The test split carries `eval_group` metadata for public MAGE rows, in-distribution rows, held-out MAGE generators, held-out human domains, and held-out Nebius generators. The build script removes exact test/train duplicates and drops test rows whose hashed text shingles overlap training rows."
    else:
        split_note = "This is the training view used by the Halo recipe. It keeps the train and validation splits and omits the test split; validation rows come only from the training pool and are used for checkpoint selection."
    return f"""---
license: other
task_categories:
  - text-classification
language:
  - en
  - fi
---

# Kilogram Halo AI-text dataset

Dataset built for the White Circle Halo Competition.

Kilogram AI-text detection combines MAGE human and machine text with fresh open-model generations produced through Nebius Token Factory. The corpus is split by prompt condition: OPEN and SHORT freeflow rows are eval-only, while other freeflow rows and values rows are training data. The eval split therefore uses a held-prompt sample of frontier-model texts from the CC BY 4.0 Model Personality Analysis Corpus. Labels use `{labels.get("1", "machine-generated")}` for class 1 and `{labels.get("0", "human-written")}` for class 0.

## Splits

{split_lines}

{split_note}

## Provenance

MAGE: `yaful/MAGE`. Fresh generations: Nebius Token Factory open models listed in the competition repository's generation script. Frontier samples: Daniel Tenner, Lume Tenner and Mira Tenner's Model Personality Analysis Corpus, CC BY 4.0, generated through OpenRouter-pinned providers. Use of the rows is subject to the upstream model, dataset and corpus terms as well as this card.
"""


def model_card(metrics: dict | None) -> str:
    result = ""
    if metrics:
        overall = metrics.get("overall", {})
        rows = "\n".join(
            f"| {name} | {value:.4f} |" for name, value in sorted(overall.items()) if isinstance(value, (int, float))
        )
        result = f"""
## Reported evaluation

| metric | value |
|---|---:|
{rows}

These numbers are from the competition evaluation script and dataset named in the model card metadata.
"""
    return f"""---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
tags:
  - lora
  - text-classification
  - ai-text-detection
  - white-circle-halo
---

# Kilogram text Qwen3.5-9B Halo adapter

LoRA adapter trained with Halo for the White Circle Halo Competition.

The adapter turns `Qwen/Qwen3.5-9B` into a binary sequence classifier for machine-generated text. Class 1 means machine-generated and class 0 means human-written. It is one component of Kilogram's unified text, image and frame-sampled-video detection system.
{result}
## Use

```python
from peft import AutoPeftModelForSequenceClassification
from transformers import AutoTokenizer

model = AutoPeftModelForSequenceClassification.from_pretrained("KreatixLabs/kilogram-text-qwen3.5-9b-halo")
tokenizer = AutoTokenizer.from_pretrained("KreatixLabs/kilogram-text-qwen3.5-9b-halo")
```
"""


def write_temp(text: str, directory: Path, name: str) -> Path:
    path = directory / name
    path.write_text(text)
    return path


def publish_dataset(dataset_dir: Path, repo_id: str, token: str, private: bool) -> None:
    dataset = load_from_disk(dataset_dir)
    dataset.push_to_hub(repo_id, private=private, token=token, commit_message="Publish Kilogram Halo AI-text dataset")
    api = HfApi(token=token)
    report_path = dataset_dir / "build_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        api.upload_file(
            path_or_fileobj=str(write_temp(dataset_card(report, dataset), temp, "README.md")),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Add dataset card",
        )
        if report_path.exists():
            api.upload_file(
                path_or_fileobj=str(report_path),
                path_in_repo="build_report.json",
                repo_id=repo_id,
                repo_type="dataset",
                commit_message="Add dataset build report",
            )
    api.update_repo_settings(repo_id, repo_type="dataset", private=private)


def publish_model(adapter_dir: Path, repo_id: str, token: str, private: bool, metrics_path: Path | None) -> None:
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Publish Kilogram Halo LoRA adapter",
    )
    metrics = json.loads(metrics_path.read_text()) if metrics_path else None
    with tempfile.TemporaryDirectory() as temporary:
        api.upload_file(
            path_or_fileobj=str(write_temp(model_card(metrics), Path(temporary), "README.md")),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add model card",
        )
    api.update_repo_settings(repo_id, repo_type="model", private=private)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--trainval-dataset-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--dataset-repo", default=DATASET_REPO)
    parser.add_argument("--trainval-dataset-repo", default=TRAINVAL_DATASET_REPO)
    parser.add_argument("--model-repo", default=MODEL_REPO)
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--token-env", default="HF_PUBLISH_TOKEN")
    args = parser.parse_args()

    token = os.environ.get(args.token_env)
    if not token:
        raise RuntimeError(f"{args.token_env} is not set")
    private = not args.public
    publish_dataset(args.dataset_dir, args.dataset_repo, token, private)
    publish_dataset(args.trainval_dataset_dir, args.trainval_dataset_repo, token, private)
    publish_model(args.adapter_dir, args.model_repo, token, private, args.metrics_json)
    visibility = "public" if args.public else "private"
    print(
        json.dumps(
            {
                "dataset": args.dataset_repo,
                "trainval_dataset": args.trainval_dataset_repo,
                "model": args.model_repo,
                "visibility": visibility,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
