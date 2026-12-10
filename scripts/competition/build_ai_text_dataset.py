"""Build the Kilogram AI-text training and evaluation dataset."""

import argparse
import hashlib
import json
import math
import re
import zlib
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict

MAGE_FILES = {
    "train": "https://huggingface.co/datasets/yaful/MAGE/resolve/main/train.csv",
    "validation": "https://huggingface.co/datasets/yaful/MAGE/resolve/main/valid.csv",
    "test": "https://huggingface.co/datasets/yaful/MAGE/resolve/main/test.csv",
}

HELD_OUT_MACHINE_FAMILIES = {"flan_t5", "t0", "opt_iml"}
HELD_OUT_HUMAN_DOMAINS = {"hswag", "sci_gen"}
HELD_OUT_NEBIUS_FAMILIES = {"glm", "gemma", "kimi", "minimax"}


def normalized_text(text: str) -> str:
    return " ".join(str(text).lower().split())


def normalized_sha256(text: str) -> str:
    return hashlib.sha256(normalized_text(text).encode()).hexdigest()


def shingle_hashes(text: str, width: int = 8, stride: int = 4) -> set[int]:
    tokens = re.findall(r"[\w']+", normalized_text(text))
    if len(tokens) < width:
        return {zlib.crc32(" ".join(tokens).encode())} if tokens else set()
    return {
        zlib.crc32(" ".join(tokens[start : start + width]).encode())
        for start in range(0, len(tokens) - width + 1, stride)
    }


MAGE_DOMAINS = ("sci_gen", "hswag", "squad", "tldr", "xsum", "yelp", "eli5", "cmv", "roct", "wp")


def mage_domain(src: str) -> str:
    src = str(src)
    for domain in MAGE_DOMAINS:
        if src == f"{domain}_human" or src.startswith(f"{domain}_machine_"):
            return domain
    return src.split("_", 1)[0]


def mage_machine_family(src: str) -> str:
    parts = str(src).split("_")
    for marker in ("specified", "topical", "continuation"):
        if marker in parts:
            suffix = "_".join(parts[parts.index(marker) + 1 :])
            break
    else:
        suffix = parts[-1]
    if suffix.startswith("flan_t5"):
        return "flan_t5"
    if suffix.startswith("opt_iml"):
        return "opt_iml"
    if suffix.startswith("opt_"):
        return "opt"
    if suffix.startswith("t0_"):
        return "t0"
    if suffix in {"13B", "30B", "65B", "7B"}:
        return "llama"
    return suffix.lower()


def load_mage(cache_dir: Path) -> pd.DataFrame:
    frames = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for split, url in MAGE_FILES.items():
        path = cache_dir / f"mage-{split}.csv"
        if not path.exists():
            dataframe = pd.read_csv(url)
            dataframe.to_csv(path, index=False)
        else:
            dataframe = pd.read_csv(path)
        dataframe["mage_split"] = split
        frames.append(dataframe)
    return pd.concat(frames, ignore_index=True)


def read_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with path.open() as source:
        for line_number, line in enumerate(source, 1):
            if line.strip():
                row = json.loads(line)
                row["input_file"] = f"{path.name}:{line_number}"
                rows.append(row)
    return pd.DataFrame(rows)


def standardize_mage(dataframe: pd.DataFrame) -> pd.DataFrame:
    rows = pd.DataFrame()
    rows["text"] = dataframe["text"].astype(str)
    rows["label"] = 1 - dataframe["label"].astype(int)
    rows["src"] = dataframe["src"].astype(str)
    rows["domain"] = rows["src"].map(mage_domain)
    rows["generator_family"] = rows.apply(
        lambda row: "human" if row["label"] == 0 else mage_machine_family(row["src"]), axis=1
    )
    rows["generator"] = rows["generator_family"]
    rows["modality"] = "text"
    rows["lang"] = "en"
    rows["sha256"] = rows["text"].map(normalized_sha256)
    rows["mage_split"] = dataframe["mage_split"]
    return rows


def generated_family(generator: str) -> str:
    name = generator.split("/")[-1].lower()
    for prefix in ("gpt-oss", "gpt", "deepseek", "nemotron", "qwen", "gemma", "gemini", "glm", "minimax", "kimi", "claude", "fable"):
        if name.startswith(prefix):
            return prefix.replace("-", "_")
    return re.split(r"[-_]", name, maxsplit=1)[0]


def standardize_generated(dataframe: pd.DataFrame) -> pd.DataFrame:
    rows = dataframe.copy()
    rows["text"] = rows["text"].astype(str)
    rows["label"] = rows["label"].astype(int)
    rows["src"] = rows["src"].astype(str)
    rows["generator_family"] = rows["generator_family"].astype(str).str.lower()
    rows["generator"] = rows["generator"].astype(str)
    generated = rows["generator"].str.contains("/", regex=False)
    rows.loc[generated, "generator_family"] = rows.loc[generated, "generator"].map(generated_family)
    rows["domain"] = rows["domain"].astype(str)
    rows["modality"] = "text"
    rows["lang"] = rows.get("lang", "en")
    rows["sha256"] = rows["text"].map(normalized_sha256)
    if "mage_split" not in rows:
        rows["mage_split"] = "generated"
    else:
        rows["mage_split"] = rows["mage_split"].fillna("generated")
    return rows


def frontier_sort_key(model: str, sample_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:frontier:{model}:{sample_id}".encode()).hexdigest()


def read_frontier_json(path: Path, per_model: int, seed: int) -> pd.DataFrame:
    payload = json.loads(path.read_text())
    model = payload.get("model") or path.stem
    samples = payload.get("samples", [])
    quotas = {
        ("freeflow", "LONG"): 3,
        ("freeflow", "MID"): 3,
        ("freeflow", "OPEN"): 3,
        ("freeflow", "SHORT"): 3,
        ("freeflow", "VARY"): 3,
        ("values", "G1"): 6,
        ("values", "G2"): 6,
        ("values", "G3"): 6,
        ("values", "CTRL1"): 3,
        ("values", "CTRL2"): 4,
    }
    picked = []
    picked_ids = set()
    for (sample_type, condition), quota in quotas.items():
        candidates = [
            sample
            for sample in samples
            if sample.get("type") == sample_type and sample.get("condition") == condition and sample.get("result")
        ]
        candidates.sort(key=lambda sample: frontier_sort_key(model, sample.get("sample_id", ""), seed))
        for sample in candidates[:quota]:
            picked.append(sample)
            picked_ids.add(sample.get("sample_id"))
    if len(picked) < per_model:
        remainder = [sample for sample in samples if sample.get("result") and sample.get("sample_id") not in picked_ids]
        remainder.sort(key=lambda sample: frontier_sort_key(model, sample.get("sample_id", ""), seed))
        picked.extend(remainder[: per_model - len(picked)])
    rows = []
    for sample in picked[:per_model]:
        result = str(sample.get("result", "")).strip()
        if not result:
            continue
        sample_id = str(sample.get("sample_id", "sample"))
        sample_type = str(sample.get("type", "sample"))
        condition = str(sample.get("condition", "unknown"))
        requested = str(sample.get("model_requested") or sample.get("model") or model)
        rows.append(
            {
                "text": result,
                "label": 1,
                "src": f"frontier_{model}_{sample_type}_{condition}_{sample_id}",
                "generator": requested,
                "generator_family": generated_family(requested),
                "domain": f"frontier-{sample_type}-{condition}",
                "modality": "text",
                "lang": "en",
                "mage_split": "frontier",
                "input_file": f"{path.name}:{sample_id}",
            }
        )
    return pd.DataFrame(rows)


def cap_sources(dataframe: pd.DataFrame, max_per_source: int, max_per_human_source: int, seed: int) -> pd.DataFrame:
    def cap(group: pd.DataFrame) -> pd.DataFrame:
        is_human = bool((group["label"] == 0).all())
        limit = max_per_human_source if is_human else max_per_source
        if limit <= 0:
            return group
        return group.sample(n=min(len(group), limit), random_state=seed)

    return dataframe.groupby("src", group_keys=False).apply(cap)


def balance_train_rows(dataframe: pd.DataFrame, machine_to_human_ratio: float, seed: int) -> pd.DataFrame:
    if machine_to_human_ratio <= 0:
        return dataframe
    human = dataframe[dataframe["label"] == 0]
    machine = dataframe[dataframe["label"] == 1]
    generated = machine[machine["mage_split"] == "generated"]
    mage_machine = machine[machine["mage_split"] != "generated"]
    machine_limit = int(len(human) * machine_to_human_ratio)
    if machine_limit <= 0 or len(machine) <= machine_limit:
        return dataframe
    mage_limit = max(0, machine_limit - len(generated))
    mage_machine = mage_machine.sample(n=min(len(mage_machine), mage_limit), random_state=seed)
    return pd.concat([human, mage_machine, generated], ignore_index=True)


def validation_sort_key(sha256: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:validation:{sha256}".encode()).hexdigest()


def split_validation_rows(
    train: pd.DataFrame, validation_rows: int, machine_to_human_ratio: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if validation_rows <= 0:
        return train, train.iloc[0:0].copy()
    machine_target = round(validation_rows * machine_to_human_ratio / (machine_to_human_ratio + 1))
    human_target = validation_rows - machine_target
    picked_indices = []
    for label, target in ((1, machine_target), (0, human_target)):
        candidates = train[train["label"] == label].copy()
        candidates["_validation_key"] = candidates["sha256"].map(lambda value: validation_sort_key(value, seed))
        picked = candidates.sort_values("_validation_key").head(min(target, len(candidates)))
        picked_indices.extend(picked.index.tolist())
    validation = train.loc[picked_indices].copy()
    validation["eval_group"] = "train_validation"
    train_fit = train.drop(index=picked_indices).copy()
    return train_fit, validation


def eval_control_bucket(sha256: str) -> int:
    return int(str(sha256)[:2], 16) % 4


def assign_eval_group(row: pd.Series) -> str:
    if row["mage_split"] == "frontier":
        return "frontier_heldout_generator"
    if row["mage_split"] == "generated" and row["generator_family"] in HELD_OUT_NEBIUS_FAMILIES:
        return "nebius_heldout_generator"
    if row["label"] == 1 and row["generator_family"] in HELD_OUT_MACHINE_FAMILIES:
        return "mage_heldout_generator"
    if row["domain"] in HELD_OUT_HUMAN_DOMAINS:
        return "mage_heldout_domain"
    if row["label"] == 0 and row["mage_split"] in {"validation", "test"}:
        bucket = eval_control_bucket(row["sha256"])
        if bucket == 0:
            return "nebius_heldout_generator"
        if bucket == 1:
            return "mage_heldout_generator"
        if bucket == 2:
            return "frontier_heldout_generator"
    if row["mage_split"] in {"validation", "test"}:
        return "mage_public"
    return "train_pool"


def split_rows(dataframe: pd.DataFrame, seed: int, id_test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataframe = dataframe.copy()
    dataframe["eval_group"] = dataframe.apply(assign_eval_group, axis=1)
    heldout = dataframe[dataframe["eval_group"] != "train_pool"]
    pool = dataframe[dataframe["eval_group"] == "train_pool"].copy()
    bucket = pool["sha256"].map(lambda value: int(str(value)[:4], 16) / 0xFFFF)
    id_test = pool[bucket < id_test_fraction].copy()
    id_test["eval_group"] = "in_distribution"
    train = pool[bucket >= id_test_fraction].copy()
    test = pd.concat([heldout, id_test], ignore_index=True)
    return train, test


def drop_test_overlap(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    train_hashes = set(train["sha256"])
    exact_before = len(test)
    test = test[~test["sha256"].isin(train_hashes)].copy()
    exact_dropped = exact_before - len(test)

    train_shingles = set()
    for text in train["text"]:
        train_shingles.update(shingle_hashes(text))
    keep = []
    near_dropped = 0
    for text in test["text"]:
        overlap = len(shingle_hashes(text) & train_shingles)
        if overlap >= 2:
            near_dropped += 1
            keep.append(False)
        else:
            keep.append(True)
    test = test[keep].copy()
    return test, {"exact_duplicates_dropped": exact_dropped, "near_duplicates_dropped": near_dropped}


def cap_test_group(group: pd.DataFrame, max_rows: int, machine_to_human_ratio: float, seed: int) -> pd.DataFrame:
    machine = group[group["label"] == 1]
    human = group[group["label"] == 0]
    if machine.empty or human.empty or machine_to_human_ratio <= 0:
        return group.sample(n=min(len(group), max_rows), random_state=seed)
    human_n = min(
        len(human),
        math.ceil(max_rows / (machine_to_human_ratio + 1)),
        math.ceil(len(machine) / machine_to_human_ratio),
    )
    machine_n = min(len(machine), max_rows - human_n, math.floor(human_n * machine_to_human_ratio))
    picked = [
        machine.sample(n=machine_n, random_state=seed),
        human.sample(n=human_n, random_state=seed),
    ]
    return pd.concat(picked, ignore_index=True)


def cap_test_rows(test: pd.DataFrame, max_rows: int, machine_to_human_ratio: float, seed: int) -> pd.DataFrame:
    return test.groupby("eval_group", group_keys=False).apply(
        lambda group: cap_test_group(group, max_rows, machine_to_human_ratio, seed)
    )


def finalize(dataframe: pd.DataFrame, seed: int) -> pd.DataFrame:
    columns = [
        "text",
        "label",
        "src",
        "generator",
        "generator_family",
        "domain",
        "modality",
        "lang",
        "eval_group",
        "sha256",
    ]
    return dataframe.sample(frac=1.0, random_state=seed).reset_index(drop=True)[columns]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nebius-jsonl", nargs="*", default=[])
    parser.add_argument("--frontier-json", nargs="*", default=[])
    parser.add_argument("--frontier-samples-per-model", type=int, default=40)
    parser.add_argument("--cache-dir", default=".cache/kilogram-ai-text")
    parser.add_argument("--max-per-source", type=int, default=800)
    parser.add_argument("--max-per-human-source", type=int, default=5000)
    parser.add_argument("--machine-to-human-ratio", type=float, default=2.0)
    parser.add_argument("--id-test-fraction", type=float, default=0.03)
    parser.add_argument("--max-test-per-group", type=int, default=750)
    parser.add_argument("--validation-rows", type=int, default=500)
    parser.add_argument("--trainval-output-dir", default=None)
    parser.add_argument("--test-machine-to-human-ratio", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    mage = standardize_mage(load_mage(Path(args.cache_dir)))
    frames = [mage]
    for filename in args.nebius_jsonl:
        generated = read_jsonl(Path(filename))
        if len(generated):
            frames.append(standardize_generated(generated))
    for filename in args.frontier_json:
        frontier = read_frontier_json(Path(filename), args.frontier_samples_per_model, args.seed)
        if len(frontier):
            frames.append(standardize_generated(frontier))
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["sha256"]).copy()
    combined = cap_sources(combined, args.max_per_source, args.max_per_human_source, args.seed)

    train, test = split_rows(combined, args.seed, args.id_test_fraction)
    train_rows_before_balance = len(train)
    train = balance_train_rows(train, args.machine_to_human_ratio, args.seed)
    train, validation = split_validation_rows(train, args.validation_rows, args.machine_to_human_ratio, args.seed)
    overlap_reference = pd.concat([train, validation], ignore_index=True)
    test, dedup_report = drop_test_overlap(overlap_reference, test)
    if args.max_test_per_group > 0:
        test = cap_test_rows(test, args.max_test_per_group, args.test_machine_to_human_ratio, args.seed)
    train = finalize(train, args.seed)
    validation = finalize(validation, args.seed + 2)
    test = finalize(test, args.seed + 1)

    output = Path(args.output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = DatasetDict(
        {
            "train": Dataset.from_pandas(train, preserve_index=False),
            "validation": Dataset.from_pandas(validation, preserve_index=False),
            "test": Dataset.from_pandas(test, preserve_index=False),
        }
    )
    dataset.save_to_disk(str(output))
    if args.trainval_output_dir:
        trainval = DatasetDict({"train": dataset["train"], "validation": dataset["validation"]})
        trainval.save_to_disk(args.trainval_output_dir)

    report = {
        "rows": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
            "total": len(train) + len(validation) + len(test),
        },
        "train_rows_before_balance": train_rows_before_balance,
        "validation_rows": len(validation),
        "machine_to_human_ratio": args.machine_to_human_ratio,
        "test_by_eval_group": test["eval_group"].value_counts().to_dict(),
        "train_by_label": train["label"].value_counts().to_dict(),
        "test_by_label": test["label"].value_counts().to_dict(),
        "machine_families": sorted(combined[combined["label"] == 1]["generator_family"].unique()),
        "human_domains": sorted(combined[combined["label"] == 0]["domain"].unique()),
        "dedup": dedup_report,
        "nebius_jsonl": [str(path) for path in args.nebius_jsonl],
        "frontier_json": [str(path) for path in args.frontier_json],
        "frontier_samples_per_model": args.frontier_samples_per_model,
        "held_out_nebius_families": sorted(HELD_OUT_NEBIUS_FAMILIES),
        "label_semantics": {"1": "machine-generated", "0": "human-written"},
        "seed": args.seed,
    }
    (output / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
