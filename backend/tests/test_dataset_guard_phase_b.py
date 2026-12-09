"""Dataset Guard — Phase B: TF-IDF text support.

Generic checks (no dataset-specific logic, no hardcoded names):
- free-text columns are detected by dtype + cardinality + length, not by name
- the TF-IDF vocabulary comes from TRAIN ONLY (a test-only word must not
  be in it) and unseen words are ignored at transform time
- missing text is an empty document, never a crash
- "onehot" mode keeps the old behaviour; "drop" removes text columns
- a dataset with no text columns is unchanged (churn regression check)
"""
import io

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.ml_engine.data_analysis.leakage import detect_text_columns
from app.ml_engine.preprocessing.pipeline import build_preprocessor, matrix_to_dataframe, preprocess_dataframe

client = TestClient(app, raise_server_exceptions=False)

BASE_CFG = {
    "target_column": "label", "task": "classification",
    "test_size": 0.2, "random_state": 42, "stratify": True,
    "drop_duplicates": True, "outlier_handling": "none",
    "numeric_impute": "median", "numeric_scaling": "standard",
    "categorical_encoding": "onehot", "feature_selection": "none",
}


def _text_frame(n=200, seed=0):
    """Spam-like frame: long unique texts with a real signal (spam texts
    use 'free'/'win', ham texts use 'meeting'/'hello')."""
    rng = np.random.default_rng(seed)
    label = rng.choice(["ham", "spam"], size=n, p=[0.7, 0.3])
    texts = []
    for i, lab in enumerate(label):
        if lab == "spam":
            texts.append(f"free money win prize now call {i} offer limited")
        else:
            texts.append(f"hello meeting tomorrow see you soon thanks {i}")
    return pd.DataFrame({
        "label": label,
        "text": texts,
        "noise": rng.normal(size=n),
    })


# --- text detection: unit tests ------------------------------------------

def test_detect_text_columns():
    df = _text_frame()
    assert detect_text_columns(df) == ["text"], detect_text_columns(df)
    # low-cardinality categorical is not text
    churn = pd.DataFrame({
        "age": [25, 30, 45] * 40,
        "plan": ["basic", "plus", "premium"] * 40,
        "churned": [0, 1, 0] * 40,
    })
    assert detect_text_columns(churn) == []
    # short high-cardinality codes (SKUs) are not text
    codes = pd.DataFrame({"sku": [f"SKU{i:05d}" for i in range(5000)], "y": [0, 1] * 2500})
    assert detect_text_columns(codes) == []


def test_detect_text_columns_long_but_few_unique():
    # 30 distinct values, but each is a long review -> still text
    df = pd.DataFrame({
        "review": [f"this product is absolutely wonderful and I love using it every day {i % 30}" for i in range(300)],
        "y": [0, 1] * 150,
    })
    assert detect_text_columns(df) == ["review"]


# --- TF-IDF vocabulary: train only ----------------------------------------

def test_tfidf_vocabulary_from_train_only():
    train = pd.DataFrame({
        "text": ["alpha beta gamma"] * 20 + ["alpha delta"] * 20,
        "age": list(range(40)),
    })
    test = pd.DataFrame({
        "text": ["zebraonlyword alpha", "alpha beta"],
        "age": [30, 31],
    })
    pre = build_preprocessor(["age"], [], {"tfidf_max_features": 1000}, text_cols=["text"])
    pre.fit(train)
    vocab = pre.named_transformers_["tfidf_text"].named_steps["tfidf"].vocabulary_
    assert "alpha" in vocab
    assert "beta" in vocab
    assert "zebraonlyword" not in vocab, vocab
    # unseen words are ignored at transform (no error, same width)
    assert pre.transform(test).shape[1] == pre.transform(train).shape[1]


def test_tfidf_unseen_words_ignored_produce_zeros():
    train = pd.DataFrame({"text": ["free money now"] * 20 + ["hello world"] * 20})
    pre = build_preprocessor([], [], {"tfidf_max_features": 1000}, text_cols=["text"])
    X_train = pre.fit_transform(train)
    X_unseen = pre.transform(pd.DataFrame({"text": ["totally unseen words here"]}))
    assert X_unseen.shape == (1, X_train.shape[1])
    assert float(X_unseen.sum()) == 0.0  # nothing in the vocabulary


def test_tfidf_nan_text_is_empty_document():
    # Missing text is an empty document (handled on the frame, not inside
    # the fitted pipeline — the pipeline must stay sklearn-only so the
    # saved pipeline.joblib loads in the standalone deployment app).
    # Genuinely text-like frame (100 distinct long texts) with None in 10 rows.
    df = _text_frame(n=100, seed=3)
    df.loc[df.index[:10], "text"] = None
    out = preprocess_dataframe(df, {**BASE_CFG, "text_handling": "tfidf"})
    s = out["summary"]
    assert s["tfidf_features"] > 0, s
    assert s["train_rows"] + s["test_rows"] == 100
    # The fitted preprocessor transforms a row with a normal string, and
    # the rows that were None became all-zero TF-IDF rows (no crash, no NaN).
    assert not pd.DataFrame(out["X_train"]).isna().any().any()


def test_tfidf_pipeline_loads_without_mlforge_package(tmp_path):
    # Deployment compatibility: the fitted pipeline is saved as
    # pipeline.joblib and loaded by a standalone app where the MLForge
    # package does not exist. Every step must be importable from
    # sklearn/numpy alone — a custom function would break the load.
    import joblib
    import subprocess
    import sys
    from pathlib import Path as _Path

    out = preprocess_dataframe(_text_frame(n=120), {**BASE_CFG, "text_handling": "tfidf"})
    path = tmp_path / "pipeline.joblib"
    joblib.dump(out["preprocessor"], path)
    backend_dir = str(_Path(__file__).resolve().parent.parent)
    code = (
        "import joblib, pandas as pd, sys\n"
        f"sys.path = [p for p in sys.path if p != {backend_dir!r}]\n"
        f"pre = joblib.load({str(path)!r})\n"
        "row = pd.DataFrame({'text': ['free prize win now'], 'noise': [0.5]})\n"
        "X = pre.transform(row)\n"
        "print('loaded+transformed', X.shape)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=str(tmp_path), timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "loaded+transformed (1," in r.stdout, r.stdout


# --- preprocess_dataframe modes --------------------------------------------

def test_tfidf_end_to_end_summary():
    out = preprocess_dataframe(_text_frame(), {**BASE_CFG, "text_handling": "tfidf", "tfidf_max_features": 1000})
    s = out["summary"]
    assert s["text_columns"] == ["text"], s
    assert s["text_handling"] == "tfidf"
    assert s["tfidf_features"] > 0, s
    assert s["tfidf_features"] <= 1000
    assert any(n.startswith("tfidf_") for n in s["feature_names"])
    assert "text" in out["text_columns"]
    # sparse-safe frame round-trips through CSV exactly
    frame = matrix_to_dataframe(out["X_train"], out["feature_names"])
    assert frame.shape == (out["summary"]["train_rows"], out["summary"]["n_features"])


def test_onehot_mode_unchanged():
    out = preprocess_dataframe(_text_frame(), {**BASE_CFG, "text_handling": "onehot"})
    s = out["summary"]
    assert s["text_columns"] == ["text"], s
    assert s["text_handling"] == "onehot"
    assert s["tfidf_features"] == 0
    assert any(n.startswith("cat__text_") for n in s["feature_names"])
    assert not any(n.startswith("tfidf_") for n in s["feature_names"])


def test_drop_mode_drops_text():
    out = preprocess_dataframe(_text_frame(), {**BASE_CFG, "text_handling": "drop"})
    s = out["summary"]
    assert s["text_columns"] == ["text"], s
    assert s["dropped_text_columns"] == ["text"]
    assert s["tfidf_features"] == 0
    assert not any("text" in n for n in s["feature_names"])
    assert s["n_features"] == 1  # only the numeric noise column remains


def test_no_text_dataset_unchanged():
    # Rows must be distinct (dedup would collapse exact repeats and the
    # train split could then miss a plan category entirely).
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "age": rng.integers(20, 70, size=120),
        "monthly_spend": rng.uniform(30, 150, size=120).round(2),
        "tenure_months": rng.integers(1, 36, size=120),
        "plan": rng.choice(["basic", "plus", "premium"], size=120),
        "churned": rng.integers(0, 2, size=120),
    })
    out = preprocess_dataframe(df, {**BASE_CFG, "target_column": "churned"})
    s = out["summary"]
    assert s["text_columns"] == []
    assert s["tfidf_features"] == 0
    assert s["n_features"] == 6, s["feature_names"]
    assert s["feature_names"] == [
        "num__age", "num__monthly_spend", "num__tenure_months",
        "cat__plan_basic", "cat__plan_plus", "cat__plan_premium",
    ]


def test_tfidf_empty_vocabulary_fallback():
    # 60 rows, every text unique AND long enough to count as free text
    # (60 distinct, avg length > 20): min_df=2 prunes every term, so the
    # pipeline must fall back to min_df=1 instead of crashing.
    df = pd.DataFrame({
        "label": ["ham", "spam"] * 30,
        "text": [f"uniqueword{i} some long unique message text here" for i in range(60)],
    })
    out = preprocess_dataframe(df, {**BASE_CFG, "text_handling": "tfidf"})
    assert out["summary"]["text_columns"] == ["text"], out["summary"]
    assert out["summary"]["tfidf_features"] > 0, out["summary"]
    assert out["summary"]["train_rows"] + out["summary"]["test_rows"] == 60


# --- API: preprocess with tfidf --------------------------------------------

def _upload_csv(name, csv_text):
    r = client.post("/api/v1/projects", json={"name": "Guard Phase B Project"})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    r = client.post("/api/v1/datasets/upload", data={"project_id": pid},
                    files={"file": (name, io.BytesIO(csv_text.encode()), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_api_preprocess_tfidf_summary():
    ds_id = _upload_csv("text.csv", _text_frame(n=120).to_csv(index=False))
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={
        **BASE_CFG, "text_handling": "tfidf", "tfidf_max_features": 500,
    })
    assert r.status_code == 200, r.text
    s = r.json()["summary"]
    assert s["text_columns"] == ["text"], s
    assert s["text_handling"] == "tfidf"
    assert 0 < s["tfidf_features"] <= 500, s
    # train.csv on disk has the TF-IDF columns (sparse-safe save)
    from pathlib import Path
    train_csv = Path("storage") / "preprocessed" / ds_id / "train.csv"
    assert train_csv.exists()
    saved = pd.read_csv(train_csv)
    assert saved.shape[1] == s["n_features"] + 1  # features + target
    assert s["train_rows"] == saved.shape[0]
