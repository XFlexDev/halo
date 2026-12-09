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
