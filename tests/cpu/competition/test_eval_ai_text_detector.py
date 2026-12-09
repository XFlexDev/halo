import importlib.util
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).parents[3] / "scripts" / "competition" / "eval_ai_text_detector.py"
spec = importlib.util.spec_from_file_location("eval_ai_text_detector", MODULE_PATH)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def test_grouped_metrics_reads_row_dictionaries():
    rows = [
        {"label": 1, "eval_group": "heldout", "generator_family": "gemma"},
        {"label": 0, "eval_group": "heldout", "generator_family": "human"},
    ]
    result = evaluation.grouped_metrics(rows, np.asarray([0.9, 0.1]), 0.5)

    assert result["eval_group:heldout"]["accuracy"] == 1.0
    assert result["generator_family:gemma"]["rows"] == 1
    assert result["generator_family:human"]["rows"] == 1


def test_record_pad_token_id_writes_nested_text_config():
    class TextConfig:
        pad_token_id = None

    class Config:
        pad_token_id = None

        def __init__(self):
            self.text_config = TextConfig()

        def get_text_config(self):
            return self.text_config

    config = Config()
    evaluation.record_pad_token_id(config, 7)

    assert config.pad_token_id == 7
    assert config.text_config.pad_token_id == 7
