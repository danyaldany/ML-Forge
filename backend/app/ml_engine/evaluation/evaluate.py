"""Phase 7 — Model Evaluation. Real sklearn metrics only.
Classification: accuracy/precision/recall/F1/ROC-AUC, confusion matrix,
per-class classification report. Regression: MAE/MSE/RMSE/R2.
Overfitting indicator: train score minus test score on the primary metric.
A large positive gap = model memorised train (overfitting); a large negative
gap or both scores low = underfitting / no signal in the data.
Perfect-score guard (Dataset Guard Phase D): a train/test gap of 0.0 cannot
be trusted when BOTH scores are perfect (1.000) — that is itself the red
flag (usually target leakage or memorisation), so it is checked first and
warns instead of saying "no overfitting sign".
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, auc, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_recall_curve, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)


# Both scores at (or effectively at) 1.0. Tolerance so float noise (e.g.
# 0.9999999) does not hide a perfect score. Applies to accuracy/F1 for
# classification and R2 for regression — the callers pass the primary score.
PERFECT_SCORE_THRESHOLD = 0.999

# Chart data (18 Nov 2026 model-charts feature): ROC / precision-recall
# curves are returned as downsampled point lists so the JSON stays small
# even on large test sets — the curve shape is preserved, not fabricated.
MAX_CURVE_POINTS = 100


def _downsample(xs: list[float], ys: list[float], max_points: int = MAX_CURVE_POINTS) -> tuple[list[float], list[float]]:
    """Evenly spaced subsample of a curve, always keeping the first and last points."""
    n = len(xs)
    if n <= max_points:
        return xs, ys
    idx = sorted(set(int(round(i * (n - 1) / (max_points - 1))) for i in range(max_points)))
    return [xs[i] for i in idx], [ys[i] for i in idx]


def roc_curve_points(y_true, y_proba_positive, pos_label=None) -> dict | None:
    """ROC curve points for a binary classifier, or None if not computable.
    pos_label must be given when y_true holds string labels (e.g. 'Yes'/'No'):
    roc_curve, unlike roc_auc_score, refuses string labels without it."""
    try:
        kwargs = {} if pos_label is None else {"pos_label": pos_label}
        fpr, tpr, _ = roc_curve(y_true, y_proba_positive, **kwargs)
        fpr, tpr = _downsample([float(v) for v in fpr], [float(v) for v in tpr])
        return {"fpr": fpr, "tpr": tpr, "auc": float(auc(fpr, tpr))}
    except Exception:
        return None


def pr_curve_points(y_true, y_proba_positive, pos_label=None) -> dict | None:
    """Precision-recall curve points for a binary classifier, or None if not computable."""
    try:
        kwargs = {} if pos_label is None else {"pos_label": pos_label}
        precision, recall, _ = precision_recall_curve(y_true, y_proba_positive, **kwargs)
        # precision_recall_curve returns recall in increasing order here only
        # after sorting by recall; auc() needs x ascending.
        order = sorted(range(len(recall)), key=lambda i: recall[i])
        recall_s = [float(recall[i]) for i in order]
        precision_s = [float(precision[i]) for i in order]
        recall_s, precision_s = _downsample(recall_s, precision_s)
        return {"recall": recall_s, "precision": precision_s, "auc": float(auc(recall_s, precision_s))}
    except Exception:
        return None


def _overfitting_note(gap: float, train_score: float, test_score: float) -> str:
    if train_score >= PERFECT_SCORE_THRESHOLD and test_score >= PERFECT_SCORE_THRESHOLD:
        return (
            f"Warning: train ({train_score:.3f}) aur test ({test_score:.3f}) dono perfect hain — "
            "ye aam tor par target leakage ya memorisation ki nishani hai, asli seekh nahi. "
            "Is score par model ko deploy ya trust mat karo — pehle leakage flags, "
            "duplicates aur confusion matrix zaroor check karo."
        )
    if gap > 0.15:
        return f"Overfitting ka ishara: train score test se {gap:.3f} zyada hai — model ne train data yaad kar liya lagta hai."
    if train_score < 0.6 and test_score < 0.6:
        return "Train aur test dono low hain — underfitting ya data mein signal kam hai."
    if abs(gap) <= 0.05:
        return "Train aur test close hain — overfitting ka koi bara ishara nahi."
    return "Train/test gap moderate hai."


def evaluate_model(model, X_train, y_train, X_test, y_test, task: str) -> dict:
    y_pred_train = model.predict(X_train)
    y_pred = model.predict(X_test)
    if task == "classification":
        y_proba = None
        if hasattr(model, "predict_proba"):
            try:
                y_proba = model.predict_proba(X_test)
            except Exception:
                y_proba = None
        classes = sorted(set(y_test.tolist()))
        cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()
        report = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)
        # JSON-safe: keys as strings
        per_class = {str(k): {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v for k, v in report.items()}
        roc_auc = None
        roc_curve_data = None
        pr_curve_data = None
        if y_proba is not None and len(classes) == 2:
            try:
                roc_auc = float(roc_auc_score(y_test, y_proba[:, 1]))
            except Exception:
                roc_auc = None
            # Chart data: real ROC / PR curves from the test-set probabilities.
            # Positive class = classes[1] (same column as y_proba[:, 1]).
            roc_curve_data = roc_curve_points(y_test, y_proba[:, 1], pos_label=classes[1])
            pr_curve_data = pr_curve_points(y_test, y_proba[:, 1], pos_label=classes[1])
        train_acc = float(accuracy_score(y_train, y_pred_train))
        test_acc = float(accuracy_score(y_test, y_pred))
        test_metrics = {
            "accuracy": test_acc,
            "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            "roc_auc": roc_auc,
        }
        return {
            "task": task,
            "test_metrics": test_metrics,
            "train_metrics": {"accuracy": train_acc, "f1": float(f1_score(y_train, y_pred_train, average="weighted", zero_division=0))},
            "confusion_matrix": {"labels": [str(c) for c in classes], "matrix": cm, "total": int(len(y_test))},
            "classification_report": per_class,
            "roc_curve": roc_curve_data,
            "pr_curve": pr_curve_data,
            "overfitting": {"train_minus_test": float(train_acc - test_acc), "note": _overfitting_note(train_acc - test_acc, train_acc, test_acc)},
        }
    mse = float(mean_squared_error(y_test, y_pred))
    train_r2 = float(r2_score(y_train, y_pred_train))
    test_r2 = float(r2_score(y_test, y_pred))
    return {
        "task": task,
        "test_metrics": {
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "r2": test_r2,
        },
        "train_metrics": {"r2": train_r2, "mae": float(mean_absolute_error(y_train, y_pred_train))},
        "residuals": {"mean": float(np.mean(y_test - y_pred)), "std": float(np.std(y_test - y_pred))},
        "overfitting": {"train_minus_test": float(train_r2 - test_r2), "note": _overfitting_note(train_r2 - test_r2, train_r2, test_r2)},
    }
