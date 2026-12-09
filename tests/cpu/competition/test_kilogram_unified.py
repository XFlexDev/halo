import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

MODULE_PATH = Path(__file__).parents[3] / "scripts" / "competition" / "kilogram_unified.py"
spec = importlib.util.spec_from_file_location("kilogram_unified", MODULE_PATH)
unified = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unified)


def frame(score):
    return {"model_score_ai": score}


def test_video_frame_aggregation_ai_on_repeated_positive_frames():
    result = unified.aggregate_frame_scores([frame(0.9), frame(0.8), frame(0.1), frame(0.1)])
    assert result["verdict"] == "AI"
    assert result["ai_frame_share"] == 0.5


def test_video_frame_aggregation_no_ai_when_every_frame_is_low():
    result = unified.aggregate_frame_scores([frame(0.1), frame(0.2), frame(0.05)])
    assert result["verdict"] == "No AI"


def test_machine_class_index_prefers_kilogram_positive_label():
    class Config:
        label2id = {"0": 0, "1": 1}

    assert unified.machine_class_index(Config()) == 1
