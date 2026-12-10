import importlib.util
from pathlib import Path

import pandas as pd

MODULE_PATH = Path(__file__).parents[3] / "scripts" / "competition" / "build_ai_text_dataset.py"
spec = importlib.util.spec_from_file_location("build_ai_text_dataset", MODULE_PATH)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def mage_frame(rows):
    frame = pd.DataFrame(rows, columns=["text", "label", "src"])
    frame["mage_split"] = "train"
    return frame


def test_mage_labels_flip_to_kilogram_machine_positive():
    rows = build.standardize_mage(
        mage_frame(
            [
                ("machine text", 0, "wikipedia_specified_flan_t5"),
                ("human text", 1, "reddit"),
            ]
        )
    )
    assert rows["label"].tolist() == [1, 0]
    assert rows["generator_family"].tolist() == ["flan_t5", "human"]


def test_machine_family_parser_covers_mage_suffixes():
    assert build.mage_machine_family("wikipedia_specified_flan_t5") == "flan_t5"
    assert build.mage_machine_family("reddit_topical_opt_13B") == "opt"
    assert build.mage_machine_family("news_continuation_t0") == "t0"
    assert build.mage_machine_family("scientific_specified_opt_iml") == "opt_iml"


def test_exact_test_overlap_is_dropped():
    repeated = "the same normalized text"
    train = pd.DataFrame({"text": [repeated], "sha256": [build.normalized_sha256(repeated)]})
    test = pd.DataFrame({"text": [repeated.upper()], "sha256": [build.normalized_sha256(repeated)]})
    kept, report = build.drop_test_overlap(train, test)
    assert kept.empty
    assert report["exact_duplicates_dropped"] == 1


def test_heldout_groups_include_machine_and_human_controls(monkeypatch):
    def row(label, domain, split, family="gpt"):
        text = f"row {label} {domain} {split} {family}"
        return pd.Series(
            {
                "label": label,
                "domain": domain,
                "mage_split": split,
                "generator_family": family,
                "sha256": build.normalized_sha256(text),
            }
        )

    assert build.assign_eval_group(row(1, "hswag", "train")) == "mage_heldout_domain"
    monkeypatch.setattr(build, "eval_control_bucket", lambda sha256: 0)
    assert build.assign_eval_group(row(0, "yelp", "validation")) == "nebius_heldout_generator"
    monkeypatch.setattr(build, "eval_control_bucket", lambda sha256: 1)
    assert build.assign_eval_group(row(0, "yelp", "test")) == "mage_heldout_generator"
    monkeypatch.setattr(build, "eval_control_bucket", lambda sha256: 2)
    assert build.assign_eval_group(row(0, "yelp", "validation")) == "frontier_heldout_generator"
    assert build.assign_eval_group(row(1, "yelp", "train", "flan_t5")) == "mage_heldout_generator"
    frontier = row(1, "frontier-freeflow-LONG", "frontier", "gpt")
    assert build.assign_eval_group(frontier) == "frontier_heldout_generator"


def test_validation_split_is_disjoint_and_deterministic():
    rows = []
    for index in range(40):
        rows.append(
            {
                "text": f"machine {index}",
                "label": 1,
                "sha256": build.normalized_sha256(f"machine {index}"),
                "eval_group": "train_pool",
            }
        )
        rows.append(
            {
                "text": f"human {index}",
                "label": 0,
                "sha256": build.normalized_sha256(f"human {index}"),
                "eval_group": "train_pool",
            }
        )
    train = pd.DataFrame(rows)
    fit_one, validation_one = build.split_validation_rows(train, 12, 2.0, 7)
    fit_two, validation_two = build.split_validation_rows(train, 12, 2.0, 7)
    assert len(validation_one) == 12
    assert len(fit_one) == len(train) - 12
    assert validation_one["sha256"].tolist() == validation_two["sha256"].tolist()
    assert not set(validation_one["sha256"]) & set(fit_one["sha256"])
    assert set(validation_one["eval_group"]) == {"train_validation"}


def test_frontier_selection_is_stratified_and_deterministic(tmp_path):
    payload = {"model": "demo-model", "samples": []}
    for sample_type, condition, count in [
        ("freeflow", "LONG", 5),
        ("freeflow", "MID", 5),
        ("freeflow", "OPEN", 5),
        ("freeflow", "SHORT", 5),
        ("freeflow", "VARY", 5),
        ("values", "G1", 8),
        ("values", "G2", 8),
        ("values", "G3", 8),
        ("values", "CTRL1", 5),
        ("values", "CTRL2", 5),
    ]:
        for index in range(count):
            payload["samples"].append(
                {
                    "type": sample_type,
                    "condition": condition,
                    "sample_id": f"{condition}_{index}",
                    "result": f"{condition} sample {index}",
                    "model_requested": "demo/demo-model",
                }
            )
    path = tmp_path / "demo.json"
    path.write_text(__import__("json").dumps(payload))
    one = build.read_frontier_json(path, 40, 7)
    two = build.read_frontier_json(path, 40, 7)
    assert len(one) == 59
    assert one["mage_split"].value_counts().to_dict() == {"frontier_train": 49, "frontier": 10}
    assert one["src"].tolist() == two["src"].tolist()
    assert set(one["mage_split"]) == {"frontier", "frontier_train"}
    assert one[one["mage_split"] == "frontier"].groupby("domain").size().to_dict() == {
        "frontier-freeflow-OPEN": 5,
        "frontier-freeflow-SHORT": 5,
    }
    assert not set(one[one["mage_split"] == "frontier"]["input_file"]) & set(
        one[one["mage_split"] == "frontier_train"]["input_file"]
    )


def test_frontier_training_rows_stay_out_of_eval():
    rows = pd.DataFrame(
        [
            {
                "label": 1,
                "domain": "frontier-freeflow-LONG",
                "mage_split": "frontier_train",
                "generator_family": "gpt",
                "sha256": "0000",
                "text": "frontier training row",
            },
            {
                "label": 1,
                "domain": "yelp",
                "mage_split": "train",
                "generator_family": "gpt",
                "sha256": "0001",
                "text": "ordinary training row",
            },
        ]
    )
    train, test = build.split_rows(rows, 7, 1.0)
    assert set(train["mage_split"]) == {"frontier_train"}
    assert set(test["mage_split"]) == {"train"}
    assert not (test["mage_split"] == "frontier_train").any()
