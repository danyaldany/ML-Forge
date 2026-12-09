"""Dataset Guard — Phase A: leakage scan + smart dedup.

All checks are generic (no dataset-specific logic, no hardcoded names):
a label-copy column must be flagged on ANY frame, a non-leaky column
must not be flagged, and duplicates differing only by an index column
must be dropped.
"""
import io

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.ml_engine.data_analysis.leakage import (
    duplicate_text_values,
    index_like_columns,
    scan_leakage,
)
from app.ml_engine.preprocessing.pipeline import preprocess_dataframe

client = TestClient(app, raise_server_exceptions=False)


def _leaky_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    label = rng.choice(["ham", "spam"], size=n, p=[0.7, 0.3])
    return pd.DataFrame({
        "Unnamed: 0": list(range(n)),
        "label": label,
        # exact 0/1 recode of the target -> leakage
        "label_num": [1 if v == "spam" else 0 for v in label],
        # random numeric column -> no leakage
        "noise": rng.normal(size=n),
        # weakly correlated numeric column -> no leakage
        "length": rng.integers(10, 500, size=n),
    })


# --- leakage scan: unit tests -------------------------------------------

def test_leakage_flags_numeric_recode():
    flags = scan_leakage(_leaky_frame(), "label")["flags"]
    by_col = {f["column"]: f for f in flags}
    assert "label_num" in by_col, flags
    assert by_col["label_num"]["score"] >= 0.99
    assert "noise" not in by_col
    assert "length" not in by_col
    assert "Unnamed: 0" not in by_col  # index-like columns are ignored


def test_leakage_flags_string_copy_of_target():
    df = pd.DataFrame({
        "target": ["a", "b", "a", "b"] * 50,
        "target_copy": ["a", "b", "a", "b"] * 50,
        "other": list(range(200)),
    })
    flags = scan_leakage(df, "target")["flags"]
    by_col = {f["column"]: f for f in flags}
    assert "target_copy" in by_col
    assert by_col["target_copy"]["method"] == "exact_copy"
    assert "other" not in by_col


def test_leakage_no_flags_on_clean_frame():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "y": rng.choice([0, 1], size=300),
        "x1": rng.normal(size=300),
        "x2": rng.integers(0, 5, size=300),
        "cat": rng.choice(["p", "q", "r"], size=300),
    })
    assert scan_leakage(df, "y")["flags"] == []


def test_leakage_regression_target_copy():
    rng = np.random.default_rng(2)
    y = rng.normal(size=200)
    df = pd.DataFrame({"y": y, "y_copy": y * 2 + 1, "x": rng.normal(size=200)})
    flags = scan_leakage(df, "y", task="regression")["flags"]
    assert {f["column"] for f in flags} == {"y_copy"}


# --- index-like columns + smart dedup: unit tests -----------------------

def test_index_like_columns():
    df = pd.DataFrame({
        "Unnamed: 0": [5, 9, 2],
        "seq": [0, 1, 2],
        "random_id": [7, 3, 9],
        "value": [1.5, 2.5, 3.5],
    })
    found = index_like_columns(df)
    assert "Unnamed: 0" in found
    assert "seq" in found
    assert "random_id" not in found  # unique but not monotonic
    assert "value" not in found


def test_smart_dedup_ignores_index_column():
    # 30 rows; first and last differ only by the index column.
    # text has 29 distinct values (> 20) so it counts as text-like.
    texts = [f"msg {i}" for i in range(29)] + ["msg 0"]
    labels = ["ham" if i % 2 == 0 else "spam" for i in range(29)] + ["ham"]
    df = pd.DataFrame({
        "Unnamed: 0": list(range(30)),
        "label": labels,
        "text": texts,
    })
    out = preprocess_dataframe(df, {
        "target_column": "label", "task": "classification",
        "drop_duplicates": True, "test_size": 0.2, "random_state": 42,
    })
    s = out["summary"]
    # rows 0 and 29 differ only by the index column -> 1 duplicate dropped
    assert s["duplicates_dropped"] == 1, s
    assert "Unnamed: 0" in s["dedup_ignored_columns"], s
    # duplicate values inside the text column are counted
    assert s["duplicate_text_values"] == {"text": 1}, s


def test_duplicate_text_values_ignores_low_cardinality():
    df = pd.DataFrame({
        "plan": ["basic", "plus", "basic", "premium"] * 25,
        "text": [f"msg {i}" for i in range(100)],
    })
    assert duplicate_text_values(df) == {}  # plan repeats by nature; text is unique


# --- API: preprocess summary carries the flags --------------------------

def _upload_csv(name, csv_text):
    r = client.post("/api/v1/projects", json={"name": "Guard Phase A Project"})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    r = client.post("/api/v1/datasets/upload", data={"project_id": pid},
                    files={"file": (name, io.BytesIO(csv_text.encode()), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _preprocess(ds_id, target):
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={
        "target_column": target, "task": "classification", "test_size": 0.2,
        "random_state": 42, "stratify": True, "drop_duplicates": True,
        "outlier_handling": "none", "numeric_impute": "median",
        "numeric_scaling": "standard", "categorical_encoding": "onehot",
        "feature_selection": "none",
    })
    assert r.status_code == 200, r.text
    return r.json()["summary"]


def test_api_preprocess_flags_leaky_column():
    df = _leaky_frame(n=200)
    ds_id = _upload_csv("leaky.csv", df.to_csv(index=False))
    s = _preprocess(ds_id, "label")
    flagged = {f["column"] for f in s["leakage_flags"]}
    assert "label_num" in flagged, s
    assert "noise" not in flagged
    assert "Unnamed: 0" in s["dedup_ignored_columns"]
