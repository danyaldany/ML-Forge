"""High-cardinality guard + blank-string handling (Nov 2026 fixes).

Generic checks (no dataset-specific logic, no hardcoded column names):
- empty / whitespace-only strings count as missing, in the profiler and
  in preprocessing — they are not real values
- an object column whose non-missing values parse as numbers at >= 90%
  becomes numeric (imputed + scaled); below the threshold it stays
  categorical
- a categorical column with more distinct values than
  max_onehot_categories (default 50) is DROPPED from the features and
  listed visibly in the summary — never silently, and never one-hot
  encoded into thousands of features
- free-text columns still go to TF-IDF even with high cardinality
- churn_sample.csv is unchanged (regression check)
"""
import numpy as np
import pandas as pd

from app.ml_engine.data_analysis.leakage import (
    convert_numeric_like_columns,
    detect_numeric_like_columns,
    high_cardinality_columns,
    normalize_blank_strings,
)
from app.ml_engine.data_analysis.profiler import load_dataframe, profile_dataframe
from app.ml_engine.preprocessing.pipeline import preprocess_dataframe

BASE_CFG = {
    "target_column": "label", "task": "classification",
    "test_size": 0.2, "random_state": 42, "stratify": True,
    "drop_duplicates": True, "outlier_handling": "none",
    "numeric_impute": "median", "numeric_scaling": "standard",
    "categorical_encoding": "onehot", "feature_selection": "none",
}


def _charges_frame(n=200, seed=0):
    """TotalCharges-like: object column of numbers-as-text with blank
    strings, plus an id-like column and a real categorical."""
    rng = np.random.default_rng(seed)
    charges = [f"{v:.2f}" for v in rng.uniform(20, 8000, size=n)]
    for i in range(0, n, 20):
        charges[i] = " " if i % 40 == 0 else ""
    label = rng.choice([0, 1], size=n, p=[0.7, 0.3])
    return pd.DataFrame({
        "label": label,
        "charges": charges,
        "id_col": [f"ID-{i:04d}" for i in range(n)],
        "plan": rng.choice(["basic", "premium", "standard"], size=n),
    })


# --- blank strings are missing ------------------------------------------

def test_blank_strings_counted_as_missing_in_profiler():
    df = _charges_frame()
    assert (df["charges"].astype(str).str.strip() == "").sum() == 10
    profile = profile_dataframe(df)
    assert profile["missing"]["charges"] == 10
    assert profile["missing_pct"]["charges"] == 5.0
    assert any("missing values" in q for q in profile["quality_checks"])


def test_load_dataframe_normalizes_whitespace_blanks(tmp_path):
    path = tmp_path / "blanks.csv"
    path.write_text("label,charges\n0,100.5\n1, \n0,\n1,200.0\n")
    df = load_dataframe(path)
    assert int(df["charges"].isna().sum()) == 2


def test_normalize_blank_strings_is_idempotent():
    df = pd.DataFrame({"a": ["x", " ", "", None, "y"]})
    once = normalize_blank_strings(df)
    assert int(once["a"].isna().sum()) == 3
    twice = normalize_blank_strings(once)
    assert int(twice["a"].isna().sum()) == 3


# --- numeric-like detection / conversion ---------------------------------

def test_numeric_like_column_becomes_numeric():
    df = _charges_frame()
    # On the raw frame the 10 blanks count as unparseable (0.95) — still
    # above the 0.90 threshold, so the column is detected.
    info = detect_numeric_like_columns(df)
    assert [e["column"] for e in info] == ["charges"]
    assert info[0]["parse_rate"] == 0.95
    # After blank normalisation (the real pipeline order) it parses at 1.0.
    info2 = detect_numeric_like_columns(normalize_blank_strings(df))
    assert info2[0]["parse_rate"] == 1.0
    converted, _ = convert_numeric_like_columns(df)
    assert pd.api.types.is_numeric_dtype(converted["charges"].dtype)
    assert int(converted["charges"].isna().sum()) == 10


def test_column_below_parse_threshold_stays_categorical():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "label": [0, 1] * 50,
        "mixed": (["abc"] * 50 + ["123"] * 50),
        "num": rng.normal(size=100),  # keeps rows distinct for dedup
    })
    info = detect_numeric_like_columns(df)
    assert info == []
    result = preprocess_dataframe(df, dict(BASE_CFG))
    assert "mixed" in result["categorical_columns"]
    assert result["summary"]["converted_to_numeric"] == []


def test_numeric_like_column_in_preprocess_summary():
    df = _charges_frame()
    result = preprocess_dataframe(df, dict(BASE_CFG))
    assert "charges" in result["numeric_columns"]
    assert "charges" not in result["categorical_columns"]
    converted = result["summary"]["converted_to_numeric"]
    assert [e["column"] for e in converted] == ["charges"]
    assert converted[0]["parse_rate"] == 1.0
    # The 10 blanks were imputed (median), not one-hot encoded.
    assert not any(n.startswith("charges_") for n in result["feature_names"])


# --- high-cardinality guard ----------------------------------------------

def test_high_cardinality_column_dropped_and_listed():
    df = _charges_frame()
    result = preprocess_dataframe(df, dict(BASE_CFG))
    dropped = result["summary"]["dropped_high_cardinality_columns"]
    assert dropped == [{"column": "id_col", "distinct_values": 200}]
    assert result["summary"]["max_onehot_categories"] == 50
    assert "id_col" not in result["categorical_columns"]
    assert not any(n.startswith("id_col_") for n in result["feature_names"])
    # Without the guard this would be 200 one-hot features; with it the
    # frame is small: 1 numeric (charges) + 3 plan one-hots = 4 features.
    assert result["summary"]["n_features"] == 4


def test_raising_threshold_keeps_high_cardinality_column():
    df = _charges_frame()
    cfg = dict(BASE_CFG, max_onehot_categories=500)
    result = preprocess_dataframe(df, cfg)
    assert result["summary"]["dropped_high_cardinality_columns"] == []
    # 1 numeric + 160 id one-hots + 3 plan: the encoder is fitted on the
    # 160-row TRAIN split only, so only the 160 ids seen in train appear.
    # (Feature names carry the "cat__" transformer prefix.)
    assert result["summary"]["n_features"] == 164
    assert any("id_col_" in n for n in result["feature_names"])


def test_high_cardinality_helper_excludes_text_columns():
    texts = [f"free money win prize now call {i} offer limited time only" for i in range(100)]
    df = pd.DataFrame({"label": [0, 1] * 50, "text": texts})
    assert high_cardinality_columns(df) == []


def test_text_column_still_goes_to_tfidf_with_high_cardinality():
    rng = np.random.default_rng(0)
    label = rng.choice(["ham", "spam"], size=200, p=[0.7, 0.3])
    texts = []
    for i, lab in enumerate(label):
        texts.append(f"free money win prize now call {i} offer limited" if lab == "spam"
                     else f"hello meeting tomorrow see you soon thanks {i}")
    df = pd.DataFrame({"label": label, "text": texts, "noise": rng.normal(size=200)})
    result = preprocess_dataframe(df, dict(BASE_CFG))
    assert "text" in result["summary"]["text_columns"]
    assert result["summary"]["tfidf_features"] > 0
    assert result["summary"]["dropped_high_cardinality_columns"] == []


# --- dedup still works with blanks ---------------------------------------

def test_id_column_does_not_mask_duplicates():
    """Rows that differ ONLY by a guard-dropped id column are duplicates
    (same principle as Phase A index-like columns): 5 rows, rows 0/1
    identical except the id, rows 2/3 identical except the id."""
    df = pd.DataFrame({
        "label": [0, 0, 1, 1, 0],
        "num": [1.0, 1.0, 2.0, 2.0, 3.0],
        "cat": ["a", "a", "b", "b", "c"],
        "id_col": [f"ID-{i:04d}" for i in range(100, 105)],
    })
    # id_col has only 5 distinct values here (< 50), so force the guard
    # with a low threshold to prove the dedup interaction. Threshold 4:
    # id_col (5) is dropped, cat (3) is kept.
    result = preprocess_dataframe(df, dict(BASE_CFG, test_size=0.4, stratify=False, max_onehot_categories=4))
    assert result["summary"]["dropped_high_cardinality_columns"] == [
        {"column": "id_col", "distinct_values": 5}]
    assert result["summary"]["duplicates_dropped"] == 2
    assert result["summary"]["rows_after_cleaning"] == 3


def test_blank_normalization_does_not_break_dedup():
    df = pd.DataFrame({
        "label": [0, 0, 1, 1, 0],
        "num": [1.0, 1.0, 2.0, 3.0, 1.0],
        "cat": ["a", "a", "b", "c", ""],
    })
    result = preprocess_dataframe(df, dict(BASE_CFG, test_size=0.4, stratify=False))
    # Rows 0 and 1 are duplicates (blank in row 4 differs, so row 4 stays).
    assert result["summary"]["duplicates_dropped"] == 1
    assert result["summary"]["rows_after_cleaning"] == 4


# --- deployment: dropped column in a raw row -----------------------------

def test_preprocessor_ignores_dropped_column_at_predict_time():
    df = _charges_frame()
    result = preprocess_dataframe(df, dict(BASE_CFG))
    preprocessor = result["preprocessor"]
    raw = pd.DataFrame([{
        "charges": 123.45,
        "id_col": "ID-9999",  # dropped at preprocess; must not crash
        "plan": "basic",
    }])
    out = preprocessor.transform(raw)
    assert out.shape[1] == result["summary"]["n_features"]


# --- churn regression: nothing changes ------------------------------------

def test_churn_sample_unchanged():
    from pathlib import Path
    from app.ml_engine.data_analysis.profiler import profile_file
    path = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"
    profile = profile_file(path)
    assert profile["shape"] == {"rows": 122, "columns": 5}
    assert profile["high_cardinality_columns"] == []
    assert profile["converted_to_numeric"] == []
    df = load_dataframe(path)
    cfg = dict(BASE_CFG, target_column="churned")
    result = preprocess_dataframe(df, cfg)
    s = result["summary"]
    assert s["rows_before"] == 122 and s["rows_after_cleaning"] == 120
    assert s["train_rows"] == 96 and s["test_rows"] == 24
    assert s["n_features"] == 6
    assert s["leakage_flags"] == []
    assert s["dropped_high_cardinality_columns"] == []
    assert s["converted_to_numeric"] == []
