"""Phase 6 — AutoML Training Engine. Real sklearn computation only.

Trains ONLY the models the user selects (never every algorithm blindly),
with a configurable budget: max_models, cv_folds, search (none/random/grid).
XGBoost is used only if installed; otherwise it is reported as unavailable,
never faked.

Input is expected to be the PREPROCESSED splits from Phase 5 (already
scaled/encoded, leakage-free). Training here never re-fits preprocessing.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.ml_engine.evaluation.evaluate import pr_curve_points, roc_curve_points
from app.ml_engine.training.label_mapping import decode_predictions, encode_labels

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

CLASSIFICATION_MODELS = {
    "logistic_regression": lambda rs: LogisticRegression(max_iter=1000, random_state=rs),
    "decision_tree": lambda rs: DecisionTreeClassifier(random_state=rs),
    "random_forest": lambda rs: RandomForestClassifier(n_estimators=100, random_state=rs, n_jobs=1),
    "svm": lambda rs: SVC(probability=True, random_state=rs),
    "knn": lambda rs: KNeighborsClassifier(),
    "gradient_boosting": lambda rs: GradientBoostingClassifier(random_state=rs),
    "xgboost": lambda rs: XGBClassifier(random_state=rs, n_jobs=1, eval_metric="logloss") if XGBOOST_AVAILABLE else None,
}

REGRESSION_MODELS = {
    "linear_regression": lambda rs: LinearRegression(),
    "ridge": lambda rs: Ridge(random_state=rs),
    "lasso": lambda rs: Lasso(random_state=rs, max_iter=5000),
    "decision_tree_regressor": lambda rs: DecisionTreeRegressor(random_state=rs),
    "random_forest_regressor": lambda rs: RandomForestRegressor(n_estimators=100, random_state=rs, n_jobs=1),
    "gradient_boosting_regressor": lambda rs: GradientBoostingRegressor(random_state=rs),
    "xgboost_regressor": lambda rs: XGBRegressor(random_state=rs, n_jobs=1) if XGBOOST_AVAILABLE else None,
}

# Small, CPU-friendly search spaces (RandomizedSearchCV, n_iter=5, cv=3)
SEARCH_SPACES = {
    "random_forest": {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10], "min_samples_split": [2, 5]},
    "random_forest_regressor": {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10], "min_samples_split": [2, 5]},
    "logistic_regression": {"C": [0.1, 1.0, 10.0]},
    "ridge": {"alpha": [0.1, 1.0, 10.0]},
    "lasso": {"alpha": [0.01, 0.1, 1.0]},
    "decision_tree": {"max_depth": [None, 5, 10], "min_samples_split": [2, 5]},
    "decision_tree_regressor": {"max_depth": [None, 5, 10], "min_samples_split": [2, 5]},
}


def available_models(task: str) -> dict:
    zoo = CLASSIFICATION_MODELS if task == "classification" else REGRESSION_MODELS
    out = {}
    for name in zoo:
        if name.startswith("xgboost") and not XGBOOST_AVAILABLE:
            out[name] = {"available": False, "reason": "XGBoost is not installed in this environment."}
        else:
            out[name] = {"available": True}
    return out


def _classification_metrics(y_true, y_pred, y_proba, task_classes):
    m = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if y_proba is not None and len(task_classes) == 2:
        try:
            m["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
        except Exception:
            m["roc_auc"] = None
    else:
        m["roc_auc"] = None
    return m


def _regression_metrics(y_true, y_pred):
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_models(X_train, y_train, X_test, y_test, task: str, model_names: list[str],
                 cv_folds: int = 3, search: str = "none", random_state: int = 42,
                 max_models: int = 7) -> dict:
    zoo = CLASSIFICATION_MODELS if task == "classification" else REGRESSION_MODELS
    selected = [m for m in model_names if m in zoo][:max_models]
    if not selected:
        raise ValueError(f"No valid models selected for task '{task}'. Available: {sorted(zoo)}")
    classes = sorted(set(y_train.tolist())) if task == "classification" else []
    results = []
    skipped = []
    for name in selected:
        if name.startswith("xgboost") and not XGBOOST_AVAILABLE:
            skipped.append({"model": name, "reason": "XGBoost is not installed in this environment."})
            continue
        model = zoo[name](random_state)
        # XGBoost only accepts integer class labels (0..n-1) — a string
        # target like Telco's 'No'/'Yes' raises ValueError. Encode the
        # labels for fitting and map the predictions back before any
        # metric is computed, so all reported metrics stay in the original
        # labels. The mapping is returned as label_classes so the saved
        # artifact can map predictions back too (label_mapping.py).
        y_train_fit = y_train
        label_classes = None
        if name.startswith("xgboost") and task == "classification":
            y_train_fit, label_classes = encode_labels(y_train)
        best_params = None
        if search == "random" and name in SEARCH_SPACES:
            searcher = RandomizedSearchCV(model, SEARCH_SPACES[name], n_iter=5, cv=cv_folds,
                                          random_state=random_state, n_jobs=1)
            searcher.fit(X_train, y_train_fit)
            model = searcher.best_estimator_
            best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in searcher.best_params_.items()}
        else:
            model.fit(X_train, y_train_fit)
        y_pred_train = model.predict(X_train)
        y_pred = model.predict(X_test)
        if label_classes is not None:
            y_pred_train = decode_predictions(y_pred_train, label_classes)
            y_pred = decode_predictions(y_pred, label_classes)
        y_proba = None
        if task == "classification" and hasattr(model, "predict_proba"):
            try:
                y_proba = model.predict_proba(X_test)
            except Exception:
                y_proba = None
        if task == "classification":
            test_metrics = _classification_metrics(y_test, y_pred, y_proba, classes)
            train_metrics = _classification_metrics(y_train, y_pred_train, None, classes)
            scoring = "accuracy"
        else:
            test_metrics = _regression_metrics(y_test, y_pred)
            train_metrics = _regression_metrics(y_train, y_pred_train)
            scoring = "r2"
        cv_scores = cross_val_score(model, X_train, y_train_fit, cv=cv_folds, scoring=scoring)
        # Chart data (18 Nov 2026 model-charts feature): real ROC / PR curves
        # from the test-set probabilities, binary classification only.
        roc_curve_data = None
        pr_curve_data = None
        if task == "classification" and y_proba is not None and len(classes) == 2:
            roc_curve_data = roc_curve_points(y_test, y_proba[:, 1], pos_label=classes[1])
            pr_curve_data = pr_curve_points(y_test, y_proba[:, 1], pos_label=classes[1])
        results.append({
            "model": name,
            "test_metrics": test_metrics,
            "train_metrics": train_metrics,
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "best_params": best_params,
            "roc_curve": roc_curve_data,
            "pr_curve": pr_curve_data,
            "label_classes": label_classes,
            "fitted_model": model,
        })
    if not results:
        raise ValueError("All selected models were unavailable (e.g. XGBoost not installed).")
    primary = "f1" if task == "classification" else "r2"
    best = max(results, key=lambda r: r["test_metrics"][primary])
    return {
        "task": task,
        "results": [{k: v for k, v in r.items() if k != "fitted_model"} for r in results],
        "fitted": {r["model"]: r["fitted_model"] for r in results},
        "skipped": skipped,
        "best_model": best["model"],
        "best_metric": primary,
        "best_value": float(best["test_metrics"][primary]),
        "selection_note": f"Best by test {primary} only — not universally best. See Phase 7 for full evaluation.",
    }
