"""Model-charts feature (18 Nov 2026): ROC / PR curve data must be real,
downsampled, and present in train + evaluation responses; the experiments
list must carry each run's stored test metrics for history compare."""
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from app.main import app
from app.ml_engine.evaluation.evaluate import evaluate_model

client = TestClient(app, raise_server_exceptions=False)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "churn_sample.csv"


def _fit_binary(n_samples=120, n_features=5, random_state=0):
    X, y = make_classification(n_samples=n_samples, n_features=n_features, n_informative=3,
                               n_redundant=0, n_classes=2, random_state=random_state)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)
    model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    return model, X_train, y_train, X_test, y_test


def test_roc_pr_curves_are_real_and_bounded():
    model, X_train, y_train, X_test, y_test = _fit_binary()
    ev = evaluate_model(model, X_train, y_train, X_test, y_test, "classification")
    roc = ev["roc_curve"]
    assert roc is not None
    assert roc["fpr"][0] == 0.0 and roc["fpr"][-1] == 1.0
    assert roc["tpr"][0] == 0.0 and roc["tpr"][-1] == 1.0
    assert all(b >= a for a, b in zip(roc["fpr"], roc["fpr"][1:]))  # non-decreasing
    assert 0.0 <= roc["auc"] <= 1.0
    # AUC from the curve must match the reported ROC-AUC metric.
    assert abs(roc["auc"] - ev["test_metrics"]["roc_auc"]) < 0.05
    pr = ev["pr_curve"]
    assert pr is not None
    assert all(0.0 <= v <= 1.0 for v in pr["recall"] + pr["precision"])
    assert 0.0 <= pr["auc"] <= 1.0
    assert len(roc["fpr"]) == len(roc["tpr"])
    assert len(pr["recall"]) == len(pr["precision"])


def test_curves_downsampled_to_at_most_100_points():
    model, X_train, y_train, X_test, y_test = _fit_binary(n_samples=800)
    ev = evaluate_model(model, X_train, y_train, X_test, y_test, "classification")
    assert len(ev["roc_curve"]["fpr"]) <= 100
    assert len(ev["pr_curve"]["recall"]) <= 100
    assert len(ev["roc_curve"]["fpr"]) > 10  # still a curve, not two points


def test_curves_work_with_string_labels():
    # Telco target is 'No'/'Yes' strings — roc_curve (unlike roc_auc_score)
    # refuses string labels without pos_label, so the curves must still appear.
    model, X_train, y_train, X_test, y_test = _fit_binary()
    y_train_s = np.where(y_train == 1, "Yes", "No")
    y_test_s = np.where(y_test == 1, "Yes", "No")
    model.fit(X_train, y_train_s)
    ev = evaluate_model(model, X_train, y_train_s, X_test, y_test_s, "classification")
    assert ev["roc_curve"] is not None
    assert ev["roc_curve"]["fpr"][0] == 0.0 and ev["roc_curve"]["fpr"][-1] == 1.0
    assert ev["pr_curve"] is not None
    assert abs(ev["roc_curve"]["auc"] - ev["test_metrics"]["roc_auc"]) < 0.05


def test_no_curves_for_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = X[:, 0] * 2 + rng.normal(size=60) * 0.1
    from sklearn.linear_model import LinearRegression
    model = LinearRegression().fit(X[:45], y[:45])
    ev = evaluate_model(model, X[:45], y[:45], X[45:], y[45:], "regression")
    assert "roc_curve" not in ev and "pr_curve" not in ev


def _trained_experiment():
    r = client.post("/api/v1/projects", json={"name": "Charts Test Project"})
    pid = r.json()["id"]
    with SAMPLE.open("rb") as f:
        r = client.post("/api/v1/datasets/upload", data={"project_id": pid}, files={"file": ("churn_sample.csv", f, "text/csv")})
    ds_id = r.json()["id"]
    r = client.post(f"/api/v1/datasets/{ds_id}/preprocess", json={
        "target_column": "churned", "task": "classification", "test_size": 0.2, "random_state": 42,
        "stratify": True, "drop_duplicates": True, "outlier_handling": "none",
        "numeric_impute": "median", "numeric_scaling": "standard", "categorical_encoding": "onehot",
        "feature_selection": "none",
    })
    assert r.status_code == 200, r.text
    r = client.post(f"/api/v1/datasets/{ds_id}/train", json={
        "task": "classification", "models": ["logistic_regression", "random_forest"],
        "cv_folds": 3, "search": "none", "random_state": 42,
    })
    assert r.status_code == 200, r.text
    return r.json()


def test_train_response_has_roc_curves():
    train = _trained_experiment()
    assert len(train["results"]) == 2
    for res in train["results"]:
        roc = res.get("roc_curve")
        assert roc is not None, res["model"]
        assert roc["fpr"][0] == 0.0 and roc["fpr"][-1] == 1.0
        assert abs(roc["auc"] - res["test_metrics"]["roc_auc"]) < 0.05
        assert res.get("pr_curve") is not None


def test_evaluation_endpoint_has_curves():
    train = _trained_experiment()
    r = client.get(f"/api/v1/experiments/{train['experiment_id']}/evaluation?metric=f1")
    assert r.status_code == 200, r.text
    for ev in r.json()["evaluations"]:
        roc = ev.get("roc_curve")
        assert roc is not None, ev["model"]
        assert len(roc["fpr"]) == len(roc["tpr"])
        assert 0.0 <= roc["auc"] <= 1.0


def test_experiments_list_carries_run_metrics():
    train = _trained_experiment()
    r = client.get("/api/v1/experiments")
    assert r.status_code == 200
    exp = next(e for e in r.json() if e["id"] == train["experiment_id"])
    assert len(exp["runs"]) == 2
    for run in exp["runs"]:
        assert "f1" in run["metrics"] and "accuracy" in run["metrics"]
        assert 0.0 <= run["metrics"]["f1"] <= 1.0
