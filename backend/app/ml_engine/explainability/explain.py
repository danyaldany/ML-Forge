"""Phase 7 — Explainability.
Priority: SHAP if installed (TreeExplainer for tree models, LinearExplainer
for linear models, KernelExplainer as a capped fallback for anything else).
Fallback (always available): permutation importance on the test set — real,
model-agnostic, computed here, never invented. Plus native importance
(feature_importances_ for trees, coefficients for linear models) when present.
If SHAP is not installed, the response says so clearly with the reason.

CPU-only, so SHAP work is capped: global importance uses at most 100 test
rows (20 for the slow KernelExplainer path, 50 background rows), and a
per-prediction explanation explains exactly one row.
"""
from __future__ import annotations

import numpy as np
from sklearn.inspection import permutation_importance

from app.ml_engine.training.label_mapping import LabelMappedModel, unwrap_model


def _label_kind(v) -> str:
    return "str" if isinstance(v, (str, np.str_)) else "num"


def _wrap_if_encoded(model, y_train, probe_X, task: str):
    """Wrap a model trained on integer-encoded labels (e.g. XGBoost: the
    trainer fits it on 0..n-1 while y holds the original labels).

    sklearn scorers reject mixed label types, so permutation importance
    crashes when model.predict returns ints but y_test holds strings.
    Detect it with one probe prediction and wrap the model in a
    LabelMappedModel so predictions come back in the original labels
    (classes = sorted unique train labels — the same order LabelEncoder
    uses). No-op when kinds already match, for regression, or when the
    probe fails. SHAP unwraps the model again internally."""
    if task != "classification" or y_train is None or len(y_train) == 0:
        return model
    try:
        probe_X = np.asarray(probe_X, dtype=float)
        if probe_X.ndim == 1:
            probe_X = probe_X.reshape(1, -1)
        probe = model.predict(probe_X[:1])
    except Exception:
        return model
    if len(probe) == 0:
        return model
    y0 = np.asarray(y_train)[0]
    if _label_kind(probe[0]) == _label_kind(y0):
        return model
    classes = [c.item() if hasattr(c, "item") else c for c in np.unique(np.asarray(y_train))]
    return LabelMappedModel(model, classes)

try:
    import shap  # type: ignore
    SHAP_AVAILABLE = True
except Exception as e:
    shap = None  # type: ignore
    SHAP_AVAILABLE = False
    SHAP_ERROR = str(e)

# CPU caps for SHAP (Nov 2026 smart-features): Tree/Linear explainers are
# fast, KernelExplainer is slow — it gets far fewer rows and background.
# Global SHAP explains at most 50 test rows (a 100-tree RandomForest took
# ~30 s for 100 rows on this CPU); permutation importance runs on at most
# 500 test rows (test rows are shuffled by the split, so the first 500 are
# a random sample — full-test permutation is tens of seconds on a CPU).
SHAP_MAX_GLOBAL_ROWS = 50
SHAP_KERNEL_MAX_ROWS = 20
SHAP_MAX_BACKGROUND_ROWS = 100
SHAP_KERNEL_BACKGROUND_ROWS = 50
PERMUTATION_MAX_ROWS = 500


def _native_importance(model, feature_names: list[str]) -> list[dict] | None:
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
        if vals.sum() > 0:
            vals = vals / vals.sum()
        return [{"feature": f, "importance": float(v)} for f, v in sorted(zip(feature_names, vals), key=lambda x: -x[1])]
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim > 1:
            coef = np.abs(coef).mean(axis=0)
        else:
            coef = np.abs(coef)
        return [{"feature": f, "importance": float(v)} for f, v in sorted(zip(feature_names, coef), key=lambda x: -x[1])]
    return None


def _pick_shap_explainer(model, X_train):
    """Fastest correct SHAP explainer for this model type.

    Returns (explainer, kind): "tree" (TreeExplainer), "linear"
    (LinearExplainer), or "kernel" (KernelExplainer over predict_proba /
    predict with a small background sample). Raises on unsupported models.
    A LabelMappedModel is unwrapped first — SHAP needs the real estimator.
    """
    model = unwrap_model(model)
    if hasattr(model, "feature_importances_"):
        return shap.TreeExplainer(model), "tree"
    if hasattr(model, "coef_"):
        bg = np.asarray(X_train[:SHAP_MAX_BACKGROUND_ROWS])
        return shap.LinearExplainer(model, bg), "linear"
    # Generic fallback: KernelExplainer needs a callable, not the model.
    if hasattr(model, "predict_proba"):
        fn = lambda x: model.predict_proba(np.asarray(x))
    else:
        fn = lambda x: model.predict(np.asarray(x))
    bg = np.asarray(X_train[:SHAP_KERNEL_BACKGROUND_ROWS])
    return shap.KernelExplainer(fn, bg), "kernel"


def _shap_values_to_array(values):
    """Normalise the many shapes SHAP returns to (rows, features) for the
    positive class (binary) or the single output (regression / multiclass
    handled by taking the first output only when there is no class axis)."""
    if isinstance(values, list):
        # KernelExplainer with a multi-output function returns one array per output.
        values = values[1] if len(values) > 1 else values[0]
    vals = np.asarray(values, dtype=float)
    if vals.ndim == 3:
        # (rows, features, classes) — TreeExplainer on a binary classifier.
        vals = vals[:, :, 1] if vals.shape[2] > 1 else vals[:, :, 0]
    return vals


def _mean_abs_shap(values, feature_names: list[str]) -> list[dict]:
    vals = np.abs(_shap_values_to_array(values))
    mean_abs = vals.mean(axis=0)
    return [{"feature": f, "importance": float(v)} for f, v in sorted(zip(feature_names, mean_abs), key=lambda x: -x[1])]


def _global_shap(model, X_train, X_test, feature_names: list[str]) -> dict:
    """Global SHAP importance (mean |SHAP| over a capped test sample)."""
    explainer, kind = _pick_shap_explainer(model, X_train)
    n_rows = SHAP_KERNEL_MAX_ROWS if kind == "kernel" else SHAP_MAX_GLOBAL_ROWS
    rows = np.asarray(X_test[:n_rows])
    if kind == "kernel":
        values = explainer.shap_values(rows, nsamples="auto")
    else:
        result_obj = explainer(rows)
        values = result_obj.values if hasattr(result_obj, "values") else explainer.shap_values(rows)
    return {
        "available": True,
        "method": f"SHAP ({kind} explainer, {min(len(rows), n_rows)} test rows)",
        "mean_abs_shap": _mean_abs_shap(values, feature_names),
    }


def explain_model(model, X_train, y_train, X_test, y_test, feature_names: list[str], task: str) -> dict:
    # A model trained on integer-encoded labels (XGBoost via the trainer)
    # predicts ints while y_test holds the original string labels — wrap it
    # so permutation importance and SHAP agree on label types.
    model = _wrap_if_encoded(model, y_train, X_test, task)
    # 1) Permutation importance — real, computed on a sample of the test
    # set (≤500 rows; full-test permutation is tens of seconds on a CPU).
    scoring = "accuracy" if task == "classification" else "r2"
    X_perm, y_perm = np.asarray(X_test)[:PERMUTATION_MAX_ROWS], np.asarray(y_test)[:PERMUTATION_MAX_ROWS]
    perm = permutation_importance(model, X_perm, y_perm, n_repeats=5, random_state=42, n_jobs=1, scoring=scoring)
    perm_imp = [{"feature": f, "importance": float(v), "std": float(s)}
                for f, v, s in sorted(zip(feature_names, perm.importances_mean, perm.importances_std), key=lambda x: -x[1])]
    result: dict = {
        "feature_names": feature_names,
        "permutation_importance": perm_imp,
        "native_importance": _native_importance(model, feature_names),
        "method_note": "Permutation importance was computed on a sample of the test set (how much the score drops when a feature is shuffled). Native importance is the model's own, where available.",
    }
    # 2) SHAP — only if installed
    if SHAP_AVAILABLE:
        try:
            result["shap"] = _global_shap(model, X_train, X_test, feature_names)
        except Exception as e:
            result["shap"] = {"available": False, "reason": f"SHAP is installed but could not run on this model: {e}"}
    else:
        result["shap"] = {"available": False, "reason": "SHAP is not installed in this environment (pip install shap). Permutation importance above is the real fallback."}
    return result


def _shap_row_contributions(model, row: np.ndarray, feature_names: list[str], X_train) -> dict | None:
    """SHAP values for one row. Returns {"contributions", "base_value",
    "method"} or None when SHAP cannot run on this model."""
    if not SHAP_AVAILABLE or X_train is None:
        return None
    explainer, kind = _pick_shap_explainer(model, X_train)
    row2d = np.asarray(row, dtype=float).reshape(1, -1)
    if kind == "kernel":
        values = explainer.shap_values(row2d, nsamples="auto")
        base = explainer.expected_value
    elif kind == "tree":
        values = explainer.shap_values(row2d)
        base = explainer.expected_value
    else:  # linear
        values = explainer.shap_values(row2d)
        base = explainer.expected_value
    vals = _shap_values_to_array(values)[0]
    if isinstance(base, (list, np.ndarray)):
        base = float(np.asarray(base, dtype=float).reshape(-1)[-1])
    else:
        base = float(base)
    contrib = [{"feature": f, "contribution": float(v)}
               for f, v in sorted(zip(feature_names, vals), key=lambda x: -abs(x[1]))]
    return {"contributions": contrib, "base_value": base,
            "method": f"SHAP values for this row ({kind} explainer — each value is how much that feature moved the prediction from the base value)"}


def explain_prediction(model, row: np.ndarray, feature_names: list[str], task: str, X_test=None, y_test=None, X_train=None, y_train=None) -> dict:
    """Individual prediction explanation.
    SHAP first when it can run (exact for tree/linear models). Otherwise:
    linear models get exact coefficient contributions; anything else gets
    the clearly-labelled approximate fallback (global permutation importance
    weighted by the row's feature magnitude — NOT SHAP).
    """
    # Same encoded-label wrap as explain_model (uses y_train when given,
    # else y_test — the route passes y_train).
    model = _wrap_if_encoded(model, y_train if y_train is not None else y_test, row, task)
    pred = model.predict(row.reshape(1, -1))[0]
    # Class labels can be strings ('No'/'Yes') or numbers (0/1): return
    # numeric labels as ints, string labels as-is (int('Yes') would crash).
    try:
        pred_out = int(pred)
    except (TypeError, ValueError):
        pred_out = pred
    out: dict = {"prediction": pred_out,
                 "row": {f: float(v) for f, v in zip(feature_names, row)}}
    if SHAP_AVAILABLE:
        try:
            shap_out = _shap_row_contributions(model, row, feature_names, X_train)
        except Exception:
            shap_out = None
        if shap_out is not None:
            out["method"] = shap_out["method"]
            out["contributions"] = shap_out["contributions"]
            out["base_value"] = shap_out["base_value"]
            return out
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim > 1:
            coef = coef[1] if len(coef) > 1 else coef[0]
        contrib = [{"feature": f, "contribution": float(c * v)} for f, c, v in sorted(zip(feature_names, coef, row), key=lambda x: -abs(x[1] * x[2]))]
        out["method"] = "exact linear contributions (coefficient × feature value)"
        out["contributions"] = contrib
    elif X_test is not None and y_test is not None:
        perm = permutation_importance(model, X_test, y_test, n_repeats=3, random_state=42, n_jobs=1)
        contrib = [{"feature": f, "contribution": float(v * abs(row[i]))} for i, (f, v) in enumerate(sorted(zip(feature_names, perm.importances_mean), key=lambda x: -x[1]))]
        out["method"] = "approximate: global permutation importance × |feature value| — not SHAP, so it is labelled approximate"
        out["contributions"] = contrib
    else:
        out["method"] = "No per-feature explanation available for this model without SHAP."
        out["contributions"] = []
    return out
