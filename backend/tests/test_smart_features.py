"""Smart features (Nov 2026): one-click dataset fix, SHAP explainability,
XGBoost + SMOTE, batch prediction. Tests use real data (churn sample +
synthetic frames) and the real API — no fabricated metrics."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from app.main import app
from app.ml_engine.explainability.explain import (
    SHAP_AVAILABLE,
    explain_model,
    explain_prediction,
)
from app.ml_engine.preprocessing.pipeline import preprocess_dataframe
from app.ml_engine.training.trainer import available_models, train_models

client = TestClient(app, raise_server_exceptions=False)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"

PREPROCESS = {
    "target_column": "churned", "task": "classification", "test_size": 0.2, "random_state": 42,
    "stratify": True, "drop_duplicates": True, "outlier_handling": "none",
    "numeric_impute": "median", "numeric_scaling": "standard", "categorical_encoding": "onehot",
    "feature_selection": "none",
}


def _upload_sample():
    r = client.post("/api/v1/projects", json={"name": "Smart Test Project"})
    pid = r.json()["id"]
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid},
                        files={"file": ("churn_sample.csv", f, "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _upload_frame(df: pd.DataFrame, name: str):
    r = client.post("/api/v1/projects", json={"name": "Smart Test Project"})
    pid = r.json()["id"]
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    r = client.post("/api/v1/datasets/upload", data={"project_id": pid},
                    files={"file": (name, buf, "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _train(ds_id: str, models):
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json=PREPROCESS)
    assert r.status_code == 200, r.text
    r = client.post(f"/api/v1/datasets/{ds_id}/train", json={
        "task": "classification", "models": models, "cv_folds": 3, "search": "none", "random_state": 42})
    assert r.status_code == 200, r.text
    return r.json()


# ---------------------------------------------------------------- fix (1)
def test_fix_preview_churn_sample_only_dedup():
    ds_id = _upload_sample()
    r = client.post(f"/api/v1/datasets/{ds_id}/fix/preview",
                    json={"target_column": "churned", "task": "classification"})
    assert r.status_code == 200, r.text
    preview = r.json()
    assert preview["rows_before"] == 122
    assert preview["rows_after_estimate"] == 120  # 2 duplicate rows
    assert preview["columns_before"] == 5
    ids = [f["id"] for f in preview["fixes"]]
    assert ids == ["drop_duplicates"]
    assert preview["fixes"][0]["selected"] is True
    assert preview["fixes"][0]["warning"] is False
    assert preview["balance"]["options"] == ["none", "undersample", "oversample"]
    assert preview["balance"]["selected"] == "none"


def test_fix_apply_creates_new_dataset_original_untouched():
    ds_id = _upload_sample()
    r = client.post(f"/api/v1/datasets/{ds_id}/fix/apply",
                    json={"target_column": "churned", "task": "classification",
                          "fix_ids": ["drop_duplicates"], "balance": "none"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["original_dataset_id"] == ds_id
    new_id = body["dataset"]["id"]
    assert new_id != ds_id
    assert body["dataset"]["rows"] == 120
    assert body["summary"]["rows_before"] == 122
    assert body["summary"]["rows_after"] == 120
    # Original still has 122 rows.
    r = client.get(f"/api/v1/datasets/{ds_id}")
    assert r.json()["rows"] == 122


def test_fix_preview_leaky_file_warns_and_apply_respects_uncheck():
    rng = np.random.default_rng(0)
    n = 60
    label = rng.integers(0, 2, n)
    df = pd.DataFrame({
        "idx": range(n),
        "feature": rng.normal(size=n),
        "label": label,
        "label_num": label,
    })
    ds_id = _upload_frame(df, "leaky.csv")
    r = client.post(f"/api/v1/datasets/{ds_id}/fix/preview",
                    json={"target_column": "label", "task": "classification"})
    assert r.status_code == 200, r.text
    preview = r.json()
    by_id = {f["id"]: f for f in preview["fixes"]}
    # Index column flagged, leakage column flagged WITH a warning.
    assert "drop_index_columns" in by_id
    assert "drop_leakage:label_num" in by_id
    leak = by_id["drop_leakage:label_num"]
    assert leak["warning"] is True
    assert leak["selected"] is True  # default selected, user can uncheck
    # Apply WITHOUT the leakage fix: label_num survives.
    r = client.post(f"/api/v1/datasets/{ds_id}/fix/apply",
                    json={"target_column": "label", "task": "classification",
                          "fix_ids": ["drop_index_columns"], "balance": "none"})
    assert r.status_code == 200, r.text
    assert r.json()["dataset"]["columns_count"] == 3  # feature, label, label_num
    # Apply WITH the leakage fix: label_num is dropped.
    r = client.post(f"/api/v1/datasets/{ds_id}/fix/apply",
                    json={"target_column": "label", "task": "classification",
                          "fix_ids": ["drop_index_columns", "drop_leakage:label_num"], "balance": "none"})
    assert r.status_code == 200, r.text
    assert r.json()["dataset"]["columns_count"] == 2  # feature, label


def test_fix_apply_unknown_fix_id_is_400():
    ds_id = _upload_sample()
    r = client.post(f"/api/v1/datasets/{ds_id}/fix/apply",
                    json={"target_column": "churned", "task": "classification",
                          "fix_ids": ["drop_nothing"], "balance": "none"})
    assert r.status_code == 400


# ---------------------------------------------------------------- SMOTE (3)
def test_smote_balances_train_only_test_untouched():
    X, y = make_classification(n_samples=200, n_features=4, n_informative=3,
                               n_redundant=0, n_classes=2, weights=[0.8, 0.2], random_state=0)
    df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    df["target"] = y
    cfg = {"target_column": "target", "task": "classification", "test_size": 0.2, "random_state": 42,
           "stratify": True, "drop_duplicates": True, "outlier_handling": "none",
           "numeric_impute": "median", "numeric_scaling": "standard", "categorical_encoding": "onehot",
           "balance": "smote", "feature_selection": "none"}
    res = preprocess_dataframe(df, cfg)
    s = res["summary"]
    assert s["balance"] == "smote"
    assert s["train_class_counts_before"] == {"0": 128, "1": 32}
    assert s["train_class_counts_after"] == {"0": 128, "1": 128}
    # Test set is the untouched 20% split (40 rows, still imbalanced).
    assert s["test_class_counts"] == {"0": 32, "1": 8}
    assert res["X_train"].shape[0] == 256
    assert res["X_test"].shape[0] == 40


def test_smote_via_api_and_metrics_sane():
    ds_id = _upload_sample()
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess",
                    json={**PREPROCESS, "balance": "smote"})
    assert r.status_code == 200, r.text
    summary = r.json()["summary"]
    assert summary["balance"] == "smote"
    assert summary["train_class_counts_after"]["0"] == summary["train_class_counts_after"]["1"]
    r = client.post(f"/api/v1/datasets/{ds_id}/train", json={
        "task": "classification", "models": ["logistic_regression"],
        "cv_folds": 3, "search": "none", "random_state": 42})
    assert r.status_code == 200, r.text
    m = r.json()["results"][0]["test_metrics"]
    assert 0.0 <= m["f1"] <= 1.0 and 0.0 <= m["accuracy"] <= 1.0


# ---------------------------------------------------------------- XGBoost (3)
def test_xgboost_trains_when_installed_and_maps_string_labels():
    pytest.importorskip("xgboost")
    X, y = make_classification(n_samples=120, n_features=4, n_informative=3,
                               n_redundant=0, n_classes=2, random_state=0)
    y_str = np.where(y == 1, "Yes", "No")
    X_train, X_test, y_train, y_test = train_test_split(X, y_str, test_size=0.25, random_state=1)
    assert available_models("classification")["xgboost"]["available"] is True
    out = train_models(X_train, y_train, X_test, y_test, "classification",
                       ["xgboost"], cv_folds=3, search="none", random_state=42)
    assert out["skipped"] == []
    res = out["results"][0]
    assert res["model"] == "xgboost"
    assert res["label_classes"] == ["No", "Yes"]
    assert 0.0 <= res["test_metrics"]["f1"] <= 1.0
    assert 0.0 <= res["test_metrics"]["roc_auc"] <= 1.0
    # Predictions from the fitted model are encoded ints; the artifact
    # wrapper maps them back — verify via the label mapping helper.
    from app.ml_engine.training.label_mapping import LabelMappedModel
    wrapped = LabelMappedModel(out["fitted"]["xgboost"], res["label_classes"])
    preds = wrapped.predict(X_test)
    assert set(np.unique(preds)) <= {"No", "Yes"}


def test_evaluation_still_works_after_fix_creates_newer_dataset():
    """Regression (smart features, Nov 2026): evaluation/explain used to
    resolve the dataset as "newest in the project" — after a one-click fix
    created a newer, un-preprocessed copy, evaluation 409'd. Experiments
    now record the dataset they trained on, so evaluation must keep
    working on the trained dataset."""
    ds_id = _upload_sample()
    train = _train(ds_id, ["logistic_regression"])
    # Create a newer, un-preprocessed copy via the fix flow.
    r = client.post(f"/api/v1/datasets/{ds_id}/fix/apply",
                    json={"target_column": "churned", "task": "classification",
                          "fix_ids": ["drop_duplicates"], "balance": "none"})
    assert r.status_code == 200, r.text
    assert r.json()["dataset"]["id"] != ds_id
    r = client.get(f"/api/v1/experiments/{train['experiment_id']}/evaluation?metric=f1")
    assert r.status_code == 200, r.text
    assert r.json()["best_model"] == "logistic_regression"
    r = client.get(f"/api/v1/experiments/{train['experiment_id']}/explain?model=logistic_regression")
    assert r.status_code == 200, r.text
    assert len(r.json()["permutation_importance"]) == 6


# ---------------------------------------------------------------- SHAP (2)
@pytest.mark.skipif(not SHAP_AVAILABLE, reason="shap not installed")
def test_shap_global_values_shape_and_nonnegative():
    X, y = make_classification(n_samples=120, n_features=5, n_informative=3,
                               n_redundant=0, n_classes=2, random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)
    model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    names = [f"f{i}" for i in range(5)]
    ex = explain_model(model, X_train, y_train, X_test, y_test, names, "classification")
    shap_info = ex["shap"]
    assert shap_info["available"] is True
    assert len(shap_info["mean_abs_shap"]) == 5
    assert all(v["importance"] >= 0 for v in shap_info["mean_abs_shap"])
    assert shap_info["mean_abs_shap"] == sorted(shap_info["mean_abs_shap"], key=lambda v: -v["importance"])


@pytest.mark.skipif(not SHAP_AVAILABLE, reason="shap not installed")
def test_shap_per_prediction_contributions():
    X, y = make_classification(n_samples=120, n_features=5, n_informative=3,
                               n_redundant=0, n_classes=2, random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)
    model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    names = [f"f{i}" for i in range(5)]
    out = explain_prediction(model, X_test[0], names, "classification",
                             X_test=X_test, y_test=y_test, X_train=X_train, y_train=y_train)
    assert "SHAP" in out["method"]
    assert len(out["contributions"]) == 5
    assert out["prediction"] in (0, 1)


# ---------------------------------------------------------------- batch predict (4)
def _registry_artifact_id(train_json, model_name):
    r = client.get("/api/v1/registry/models")
    assert r.status_code == 200
    arts = [a for a in r.json() if a["experiment_id"] == train_json["experiment_id"] and a["name"] == model_name]
    assert arts, "no registered artifact for model"
    return arts[0]["id"]


def test_batch_predict_row_count_probs_sum_to_one_extra_columns_ignored():
    ds_id = _upload_sample()
    train = _train(ds_id, ["logistic_regression"])
    art_id = _registry_artifact_id(train, "logistic_regression")
    df = pd.read_csv(SAMPLE).head(5)
    # No target column (normal for batch input), one extra column, one bad numeric.
    batch = df.drop(columns=["churned"]).copy()
    batch["extra_junk"] = "ignore-me"
    batch.loc[batch.index[0], "age"] = "not-a-number"
    buf = io.BytesIO()
    batch.to_csv(buf, index=False)
    buf.seek(0)
    r = client.post(f"/api/v1/registry/models/{art_id}/predict-batch",
                    files={"file": ("batch.csv", buf, "text/csv")})
    assert r.status_code == 200, r.text
    out = pd.read_csv(io.BytesIO(r.content))
    assert len(out) == 5
    assert "prediction" in out.columns
    assert "extra_junk" in out.columns  # input columns are echoed back
    assert set(out["prediction"].unique()) <= {0, 1}
    prob_cols = [c for c in out.columns if c.startswith("probability_")]
    assert len(prob_cols) == 2
    sums = out[prob_cols].sum(axis=1)
    assert ((sums - 1.0).abs() < 1e-6).all()


def test_batch_predict_empty_csv_and_row_cap_are_400():
    ds_id = _upload_sample()
    train = _train(ds_id, ["logistic_regression"])
    art_id = _registry_artifact_id(train, "logistic_regression")
    # Empty CSV (header only).
    buf = io.BytesIO(b"age,monthly_spend,tenure_months,plan\n")
    r = client.post(f"/api/v1/registry/models/{art_id}/predict-batch",
                    files={"file": ("empty.csv", buf, "text/csv")})
    assert r.status_code == 400
    # Over the 10,000-row cap.
    df = pd.read_csv(SAMPLE).head(5)
    big = pd.concat([df] * 2200, ignore_index=True).drop(columns=["churned"])
    buf = io.BytesIO()
    big.to_csv(buf, index=False)
    buf.seek(0)
    r = client.post(f"/api/v1/registry/models/{art_id}/predict-batch",
                    files={"file": ("big.csv", buf, "text/csv")})
    assert r.status_code == 400
    assert "10,000" in r.json()["detail"]


def test_batch_predict_xgboost_returns_original_string_labels():
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(0)
    n = 120
    X = rng.normal(size=(n, 3))
    y = np.where(X[:, 0] + X[:, 1] > 0, "Yes", "No")
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    df["label"] = y
    ds_id = _upload_frame(df, "str_labels.csv")
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={
        "target_column": "label", "task": "classification", "test_size": 0.2, "random_state": 42,
        "stratify": True, "drop_duplicates": True, "outlier_handling": "none",
        "numeric_impute": "median", "numeric_scaling": "standard", "categorical_encoding": "onehot",
        "feature_selection": "none",
    })
    assert r.status_code == 200, r.text
    r = client.post(f"/api/v1/datasets/{ds_id}/train", json={
        "task": "classification", "models": ["xgboost"], "cv_folds": 3, "search": "none", "random_state": 42})
    assert r.status_code == 200, r.text
    assert r.json()["results"][0]["label_classes"] == ["No", "Yes"]
    art_id = _registry_artifact_id(r.json(), "xgboost")
    batch = df.drop(columns=["label"]).head(4)
    buf = io.BytesIO()
    batch.to_csv(buf, index=False)
    buf.seek(0)
    r = client.post(f"/api/v1/registry/models/{art_id}/predict-batch",
                    files={"file": ("batch.csv", buf, "text/csv")})
    assert r.status_code == 200, r.text
    out = pd.read_csv(io.BytesIO(r.content))
    assert set(out["prediction"].unique()) <= {"No", "Yes"}
    assert "probability_No" in out.columns and "probability_Yes" in out.columns
