"""Dataset Guard — Phase C: class balancing (train-only, after the split).

Generic checks (no dataset-specific logic, no hardcoded class names):
- undersample downsamples every train class to the minority count
- oversample keeps every original train row and adds duplicates up to the
  majority count (random oversampling, sklearn resample — no SMOTE,
  imbalanced-learn is not installed)
- the TEST set is byte-identical with and without balancing (untouched)
- balance="none" (default) changes nothing
- regression tasks ignore the option with a note
- multiclass and single-class edge cases behave sanely
- balancing is deterministic for a fixed random_state
"""
import io

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.ml_engine.preprocessing.pipeline import preprocess_dataframe

client = TestClient(app, raise_server_exceptions=False)

BASE_CFG = {
    "target_column": "label", "task": "classification",
    "test_size": 0.2, "random_state": 42, "stratify": True,
    "drop_duplicates": True, "outlier_handling": "none",
    "numeric_impute": "median", "numeric_scaling": "standard",
    "categorical_encoding": "onehot", "feature_selection": "none",
}


def _imbalanced_frame(n_major=200, n_minor=100, seed=0):
    """Exactly 2:1 imbalance, unique numeric values per row so the
    oversample 'all original rows kept' check can compare value sets."""
    rng = np.random.default_rng(seed)
    label = np.array(["ham"] * n_major + ["spam"] * n_minor)
    order = rng.permutation(len(label))
    label = label[order]
    return pd.DataFrame({
        "label": label,
        "x": rng.normal(size=len(label)),
        "plan": rng.choice(["basic", "plus", "premium"], size=len(label)),
    })


def _multiclass_frame(seed=1):
    rng = np.random.default_rng(seed)
    label = np.array(["a"] * 100 + ["b"] * 50 + ["c"] * 25)
    order = rng.permutation(len(label))
    return pd.DataFrame({
        "label": label[order],
        "x": rng.normal(size=len(label)),
    })


# --- undersample ----------------------------------------------------------

def test_undersample_equalizes_train():
    out = preprocess_dataframe(_imbalanced_frame(), {**BASE_CFG, "balance": "undersample"})
    s = out["summary"]
    assert s["balance"] == "undersample", s
    # split first: train ham 160 / spam 80 -> undersample to 80 each
    assert s["train_class_counts_before"] == {"ham": 160, "spam": 80}, s
    assert s["train_class_counts_after"] == {"ham": 80, "spam": 80}, s
    assert s["train_rows"] == 160
    assert s["test_rows"] == 60
    assert "test set untouched" in s["balance_note"]


def test_undersample_test_unchanged():
    # test counts are the same as the no-balance run (stratified 40/20)
    out = preprocess_dataframe(_imbalanced_frame(), {**BASE_CFG, "balance": "undersample"})
    assert out["summary"]["test_class_counts"] == {"ham": 40, "spam": 20}, out["summary"]
    assert out["y_test"].tolist().count("ham") == 40
    assert out["y_test"].tolist().count("spam") == 20


# --- oversample -----------------------------------------------------------

def test_oversample_equalizes_train():
    out = preprocess_dataframe(_imbalanced_frame(), {**BASE_CFG, "balance": "oversample"})
    s = out["summary"]
    assert s["balance"] == "oversample", s
    assert s["train_class_counts_before"] == {"ham": 160, "spam": 80}, s
    assert s["train_class_counts_after"] == {"ham": 160, "spam": 160}, s
    assert s["train_rows"] == 320
    assert s["test_rows"] == 60


def test_oversample_keeps_all_original_rows():
    # Oversample must ADD rows, never drop originals: test the helper
    # directly — every original x value must still be present afterwards.
    from app.ml_engine.preprocessing.pipeline import _balance_train
    df = _imbalanced_frame()
    from sklearn.model_selection import train_test_split
    X_tr, _, y_tr, _ = train_test_split(
        df.drop(columns=["label"]), df["label"],
        test_size=0.2, random_state=42, stratify=df["label"])
    original_spam_x = set(X_tr.loc[y_tr == "spam", "x"])
    assert len(original_spam_x) == 80
    Xb, yb, info = _balance_train(X_tr, y_tr, "oversample", 42)
    assert info["applied"] is True
    assert set(Xb.loc[yb == "spam", "x"]) == original_spam_x
    assert info["counts_after"] == {"ham": 160, "spam": 160}
    # and the end-to-end run agrees on the counts
    out = preprocess_dataframe(df, {**BASE_CFG, "balance": "oversample"})
    assert out["summary"]["train_class_counts_after"] == {"ham": 160, "spam": 160}


def test_oversample_test_unchanged():
    out = preprocess_dataframe(_imbalanced_frame(), {**BASE_CFG, "balance": "oversample"})
    assert out["summary"]["test_class_counts"] == {"ham": 40, "spam": 20}, out["summary"]
    assert out["y_test"].tolist().count("ham") == 40
    assert out["y_test"].tolist().count("spam") == 20


def test_test_set_identical_across_modes():
    # Same split (same random_state + stratify) -> identical y_test no
    # matter which balance mode; only the train side may change.
    runs = {
        mode: preprocess_dataframe(_imbalanced_frame(), {**BASE_CFG, "balance": mode})
        for mode in ("none", "undersample", "oversample")
    }
    y_none = runs["none"]["y_test"]
    assert np.array_equal(runs["undersample"]["y_test"], y_none)
    assert np.array_equal(runs["oversample"]["y_test"], y_none)
    # and the balanced train sets really differ from the unbalanced one
    assert runs["undersample"]["summary"]["train_rows"] == 160
    assert runs["oversample"]["summary"]["train_rows"] == 320
    assert runs["none"]["summary"]["train_rows"] == 240


# --- defaults / edge cases -------------------------------------------------

def test_balance_none_unchanged():
    out = preprocess_dataframe(_imbalanced_frame(), {**BASE_CFG})
    s = out["summary"]
    assert s["balance"] == "none", s
    assert s["train_class_counts_before"] == s["train_class_counts_after"] == {"ham": 160, "spam": 80}
    assert s["train_rows"] == 240 and s["test_rows"] == 60
    # explicit "none" is identical to omitting the key
    out2 = preprocess_dataframe(_imbalanced_frame(), {**BASE_CFG, "balance": "none"})
    assert np.array_equal(out2["y_train"], out["y_train"])
    assert np.array_equal(out2["y_test"], out["y_test"])


def test_regression_balance_ignored():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({
        "x": rng.normal(size=100), "z": rng.normal(size=100),
        "target": rng.normal(size=100),
    })
    out = preprocess_dataframe(df, {**BASE_CFG, "target_column": "target",
                                    "task": "regression", "balance": "oversample"})
    s = out["summary"]
    assert s["balance"] == "oversample", s
    assert "ignored" in s["balance_note"].lower(), s
    assert s["train_rows"] == 80 and s["test_rows"] == 20
    assert s["train_class_counts_before"] == s["train_class_counts_after"]


def test_multiclass_balancing():
    df = _multiclass_frame()
    under = preprocess_dataframe(df, {**BASE_CFG, "balance": "undersample"})
    # train split is 80/40/20 -> undersample to 20 each
    assert under["summary"]["train_class_counts_after"] == {"a": 20, "b": 20, "c": 20}, under["summary"]
    assert under["summary"]["train_rows"] == 60
    over = preprocess_dataframe(df, {**BASE_CFG, "balance": "oversample"})
    assert over["summary"]["train_class_counts_after"] == {"a": 80, "b": 80, "c": 80}, over["summary"]
    assert over["summary"]["train_rows"] == 240
    # test untouched in both modes
    assert under["summary"]["test_class_counts"] == {"a": 20, "b": 10, "c": 5}
    assert over["summary"]["test_class_counts"] == {"a": 20, "b": 10, "c": 5}


def test_single_class_skipped():
    df = pd.DataFrame({
        "label": ["ham"] * 50,
        "x": np.random.default_rng(0).normal(size=50),
    })
    out = preprocess_dataframe(df, {**BASE_CFG, "balance": "oversample", "stratify": False})
    s = out["summary"]
    assert "single class" in s["balance_note"].lower(), s
    assert s["train_class_counts_before"] == s["train_class_counts_after"]


def test_balance_deterministic():
    df = _imbalanced_frame()
    a = preprocess_dataframe(df, {**BASE_CFG, "balance": "oversample"})
    b = preprocess_dataframe(df, {**BASE_CFG, "balance": "oversample"})
    assert np.array_equal(a["y_train"], b["y_train"])
    assert np.array_equal(np.asarray(a["X_train"]), np.asarray(b["X_train"]))


def test_invalid_balance_rejected():
    import pytest
    # "smote" is a VALID balance mode now (smart features, Nov 2026) — a
    # genuinely unknown value must still be rejected.
    with pytest.raises(ValueError, match="Unknown balance"):
        preprocess_dataframe(_imbalanced_frame(), {**BASE_CFG, "balance": "bogus"})


# --- API: preprocess with balance -------------------------------------------

def _upload_csv(name, csv_text):
    r = client.post("/api/v1/projects", json={"name": "Guard Phase C Project"})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    r = client.post("/api/v1/datasets/upload", data={"project_id": pid},
                    files={"file": (name, io.BytesIO(csv_text.encode()), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_api_preprocess_balance_summary():
    ds_id = _upload_csv("imbalanced.csv", _imbalanced_frame().to_csv(index=False))
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={
        **BASE_CFG, "balance": "oversample",
    })
    assert r.status_code == 200, r.text
    s = r.json()["summary"]
    assert s["balance"] == "oversample", s
    assert s["train_class_counts_before"] == {"ham": 160, "spam": 80}, s
    assert s["train_class_counts_after"] == {"ham": 160, "spam": 160}, s
    assert s["test_class_counts"] == {"ham": 40, "spam": 20}, s
    # train.csv on disk has the balanced row count; test.csv is untouched
    from pathlib import Path
    train_csv = Path("storage") / "preprocessed" / ds_id / "train.csv"
    test_csv = Path("storage") / "preprocessed" / ds_id / "test.csv"
    assert train_csv.exists() and test_csv.exists()
    assert pd.read_csv(train_csv).shape[0] == 320
    assert pd.read_csv(test_csv).shape[0] == 60
    assert pd.read_csv(test_csv)["label"].value_counts().to_dict() == {"ham": 40, "spam": 20}
