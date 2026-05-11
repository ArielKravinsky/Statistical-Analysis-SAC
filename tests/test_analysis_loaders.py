from pathlib import Path

import pandas as pd

from src.analysis import load_qwen_results_json, load_questionnaire1_csv


def test_load_questionnaire1_csv_has_expected_columns():
    root = Path(__file__).resolve().parents[1]
    df = load_questionnaire1_csv(root / "data" / "questionnaire_1.csv")
    assert set(df.columns) == {"participant_num", "q1_score"}
    assert pd.api.types.is_integer_dtype(df["participant_num"])
    assert pd.api.types.is_numeric_dtype(df["q1_score"])
    assert len(df) > 0


def test_load_qwen_results_json_has_expected_columns():
    root = Path(__file__).resolve().parents[1]
    df = load_qwen_results_json(root / "data" / "vlm_results_qwen_20260403_152518.json")
    assert set(df.columns) == {"participant_num", "question_num", "sim"}
    assert len(df) > 0
