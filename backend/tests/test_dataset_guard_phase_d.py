"""Dataset Guard — Phase D: perfect-score note fix.

The old overfitting note only looked at the train-test gap. When a model
scored a PERFECT 1.000 on both train and test (spam dataset, caused by
target leakage via a label_num column), the gap was 0.0, so the tool said
"Train aur test close hain — overfitting ka koi bara ishara nahi." — the
opposite of the truth. A perfect score is itself the red flag.

Generic checks (no dataset, column, or model names anywhere):
- perfect train+test (classification accuracy 1.0 / 1.0) → warning note
- near-perfect (>= 0.999 on both, float-noise tolerance) → warning note
- below the threshold on either side (0.998) → no warning, old notes apply
- small gap, large gap, and low-scores notes are byte-identical to before
- regression R2 = 1.0 / 1.0 → warning; normal regression gap → old note
- full evaluate_model path (classification + regression) carries the note
"""
import numpy as np

from app.ml_engine.evaluation.evaluate import _overfitting_note, evaluate_model

CLOSE_NOTE = "Train aur test close hain — overfitting ka koi bara ishara nahi."


class _StubModel:
    """Returns canned predictions, so evaluate_model runs end-to-end."""

    def __init__(self, pred_train, pred_test):
        self._pred_train = np.asarray(pred_train)
        self._pred_test = np.asarray(pred_test)

    def predict(self, X):
        return self._pred_train if len(X) == len(self._pred_train) else self._pred_test


def _perfect_classification():
    rng = np.random.default_rng(0)
    y_train = rng.integers(0, 2, size=40)
    y_test = rng.integers(0, 2, size=20)
    X_train = np.zeros((40, 2))
    X_test = np.zeros((20, 2))
    model = _StubModel(y_train, y_test)
    return evaluate_model(model, X_train, y_train, X_test, y_test, "classification")


def test_perfect_classification_warns():
    out = _perfect_classification()
    assert out["test_metrics"]["accuracy"] == 1.0
    assert out["train_metrics"]["accuracy"] == 1.0
    note = out["overfitting"]["note"]
    assert "Warning" in note
    assert "leakage" in note
    assert "deploy" in note
    assert CLOSE_NOTE not in note


def test_near_perfect_warns_at_threshold():
    # Float-noise tolerance: 0.9995 on both sides must still warn.
    note = _overfitting_note(0.0003, 0.9995, 0.9992)
    assert "Warning" in note
    assert "leakage" in note


def test_below_threshold_does_not_warn():
    # 0.998 is a great score, not a perfect one — old gap note applies.
    note = _overfitting_note(0.0, 0.998, 0.998)
    assert note == CLOSE_NOTE


def test_small_gap_note_unchanged():
    assert _overfitting_note(0.02, 0.90, 0.88) == CLOSE_NOTE


def test_large_gap_note_unchanged():
    note = _overfitting_note(0.35, 0.95, 0.60)
    assert note.startswith("Overfitting ka ishara")


def test_low_scores_note_unchanged():
    note = _overfitting_note(0.0, 0.40, 0.40)
    assert note == "Train aur test dono low hain — underfitting ya data mein signal kam hai."


def test_moderate_gap_note_unchanged():
    assert _overfitting_note(0.10, 0.80, 0.70) == "Train/test gap moderate hai."


def test_perfect_regression_warns():
    y_train = np.linspace(0, 10, 30)
    y_test = np.linspace(0, 10, 15)
    model = _StubModel(y_train, y_test)
    out = evaluate_model(model, np.zeros((30, 2)), y_train, np.zeros((15, 2)), y_test, "regression")
    assert out["test_metrics"]["r2"] == 1.0
    assert out["train_metrics"]["r2"] == 1.0
    note = out["overfitting"]["note"]
    assert "Warning" in note
    assert "leakage" in note
    assert CLOSE_NOTE not in note


def test_regression_normal_gap_unchanged():
    y_train = np.arange(30, dtype=float)
    y_test = np.arange(15, dtype=float)
    # Predictions slightly off: R2 close to 1 but below the threshold.
    pred_train = y_train + np.where(np.arange(30) % 10 == 0, 3.0, 0.0)
    # Smaller test error so train/test R2 stay within 0.05 of each other.
    pred_test = y_test + np.where(np.arange(15) % 5 == 0, 1.0, 0.0)
    model = _StubModel(pred_train, pred_test)
    out = evaluate_model(model, np.zeros((30, 2)), y_train, np.zeros((15, 2)), y_test, "regression")
    assert out["test_metrics"]["r2"] < 0.999
    assert out["overfitting"]["note"] == CLOSE_NOTE
