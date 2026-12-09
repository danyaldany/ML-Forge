"""XGBoost label handling (smart features, Nov 2026).

XGBoost's sklearn API only accepts integer class labels (0..n-1) — a
string target like Telco's 'No'/'Yes' raises
"Invalid classes inferred from unique values of `y`". Every other model
in the zoo trains on the original labels, so XGBoost is the special case:

* At training time (trainer.py) the labels are encoded to 0..n-1 and the
  predictions are mapped back before any metric is computed, so all
  stored metrics are in the original labels.
* The saved artifact is a plain dict {"model": <fitted model>,
  "label_classes": [...]} — a dict unpickles anywhere, so the standalone
  deployment package (which has no MLForge code) can still load it and
  map predictions back. A bare model is saved unchanged when no encoding
  was needed.
* Inside MLForge, `load_model_file` returns a `LabelMappedModel` wrapper
  whose predict/predict_proba behave exactly like the original-label
  model, so evaluation / explainability / the agent tools need no
  changes. `unwrap_model` gives the bare model back for SHAP, which
  needs the real estimator.
"""
from __future__ import annotations

import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder


def encode_labels(y_train):
    """Encode classification labels to 0..n-1 for XGBoost. Returns
    (encoded y as a numpy array, plain-Python list of original classes in
    encoder order)."""
    le = LabelEncoder()
    encoded = le.fit_transform(np.asarray(y_train))
    classes = [c.item() if hasattr(c, "item") else c for c in le.classes_]
    return encoded, classes


def decode_predictions(preds, label_classes):
    """Map 0..n-1 predictions back to the original labels."""
    arr = np.asarray(preds)
    return np.array([label_classes[int(p)] for p in arr.reshape(-1)]).reshape(arr.shape)


class LabelMappedModel:
    """Wraps a model trained on encoded labels so it behaves like a model
    trained on the original labels: predict returns original labels,
    predict_proba columns follow the original class order, classes_ is the
    original classes. Everything else (feature_importances_, coef_, ...) is
    delegated to the wrapped model. The bare model is available as
    `.underlying` (SHAP needs the real estimator)."""

    def __init__(self, model, label_classes):
        object.__setattr__(self, "underlying", model)
        object.__setattr__(self, "label_classes", list(label_classes))

    def __getattr__(self, name):
        if name in ("underlying", "label_classes"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "underlying"), name)

    @property
    def classes_(self):
        return np.asarray(object.__getattribute__(self, "label_classes"))

    def predict(self, X):
        preds = object.__getattribute__(self, "underlying").predict(X)
        return decode_predictions(preds, object.__getattribute__(self, "label_classes"))

    def predict_proba(self, X):
        return object.__getattribute__(self, "underlying").predict_proba(X)


def load_model_file(path):
    """Load a saved model artifact: a {"model", "label_classes"} dict
    becomes a LabelMappedModel; anything else is returned as-is."""
    obj = joblib.load(path)
    if isinstance(obj, dict) and "model" in obj and "label_classes" in obj:
        return LabelMappedModel(obj["model"], obj["label_classes"])
    return obj


def unwrap_model(model):
    """The bare estimator behind a LabelMappedModel (or the model itself)."""
    return getattr(model, "underlying", model)
