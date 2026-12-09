"""Phase 5 — Data Preprocessing Engine. Leakage-free by design.

Rule: split FIRST, then fit the pipeline ONLY on the training split.
The test split is only transformed, never fitted. This is enforced here —
no caller can fit on the full data through this module.

Supported (all configurable, all with safe defaults):
- drop_duplicates (default True)
- outlier handling: none | clip (IQR winsorize, bounds from TRAIN only) | drop (drop train rows outside IQR bounds)
- numeric imputation: mean | median | most_frequent
- numeric scaling: standard | minmax | none
- categorical imputation: most_frequent
- categorical encoding: onehot (handle_unknown=ignore) | ordinal
- text handling (Dataset Guard Phase B): tfidf (default) | onehot | drop.
  Free-text columns detected generically (object dtype, high cardinality
  and/or long average length) go through sklearn TfidfVectorizer
  (ngram_range (1, 2), sublinear_tf, min_df 2, max_features configurable).
  The vectorizer is fitted on TRAIN ONLY, like everything else here.
  Unseen words at predict time are ignored by the vectorizer; missing
  text is treated as an empty document.
- class balancing (Dataset Guard Phase C): none (default) | undersample |
  oversample | smote. Applied to TRAIN ONLY, AFTER the train/test split —
  never before the split and never to the test set. Balancing before the
  split would leak duplicated rows across train/test (the same class of bug
  as the 1.000 target leakage). Undersample downsamples every train class
  to the minority count; oversample upsamples every train class to the
  majority count by duplicating rows (random oversampling, sklearn
  resample). SMOTE (smart features, Nov 2026) synthesises new minority
  rows instead of duplicating — it needs a numeric matrix, so it runs on
  the ENCODED train matrix after the ColumnTransformer (unlike
  under/oversample, which run on the raw frame before encoding); a sparse
  TF-IDF matrix is densified only when small enough, otherwise SMOTE is
  skipped with a clear note. Regression tasks ignore the option.
  No hardcoded class names or counts.
- feature selection: none | kbest (mutual info for classification, f_regression for regression — fit on train only)
- high-cardinality guard (Nov 2026): categorical columns with more
  distinct values than max_onehot_categories (default 50) are DROPPED
  from the features instead of one-hot encoded; the drop is recorded in
  the summary. Free-text columns are exempt (TF-IDF). Guard-dropped
  columns are also ignored by dedup (an id must not mask duplicates).
- blank strings are missing data: "" / " " in object columns become NaN,
  and object columns that parse as numbers at >= 90% are treated as
  numeric (imputed + scaled) instead of categorical.
- train/test split: test_size, random_state, stratify for classification targets
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils import resample

from app.ml_engine.data_analysis.leakage import (
    DEFAULT_MAX_ONEHOT_CATEGORIES,
    convert_numeric_like_columns,
    detect_text_columns,
    duplicate_text_values,
    high_cardinality_columns,
    index_like_columns,
    normalize_blank_strings,
    scan_leakage,
)

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except Exception:
    SMOTE = None  # type: ignore
    SMOTE_AVAILABLE = False


def matrix_to_dataframe(X, columns: list[str]) -> pd.DataFrame:
    """Build a DataFrame from a dense or sparse transform output.

    ColumnTransformer returns a scipy sparse matrix when a TF-IDF branch is
    present (low overall density); pd.DataFrame(sparse) misreads that as a
    single column, so sparse input goes through from_spmatrix instead.
    Values round-trip exactly (verified: to_csv -> read_csv equal).
    """
    if sparse.issparse(X):
        return pd.DataFrame.sparse.from_spmatrix(X, columns=columns)
    return pd.DataFrame(X, columns=columns)


def _scaler(name: str):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    if name == "none":
        return "passthrough"
    raise ValueError(f"Unknown scaling: {name}")


def _tfidf_pipeline(config: dict, min_df: int) -> Pipeline:
    """One text column -> TF-IDF features. Unseen words are ignored by the
    vectorizer. Deliberately sklearn-only (no custom function inside): the
    fitted pipeline is saved as pipeline.joblib and loaded by the standalone
    deployment app, where the MLForge package does not exist — anything the
    pipeline references must be importable from sklearn/numpy alone.
    Missing text is handled outside the pipeline: preprocess_dataframe fills
    NaN text with "" before the split, and the deployment app template fills
    NaN in object columns before transforming a raw row."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=min_df,
            max_features=int(config.get("tfidf_max_features", 1000) or 1000))),
    ])


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str], config: dict,
                       text_cols: list[str] | None = None, min_df: int = 2) -> ColumnTransformer:
    num_steps = [
        ("imputer", SimpleImputer(strategy=config.get("numeric_impute", "median"))),
        ("scaler", _scaler(config.get("numeric_scaling", "standard"))),
    ]
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)
         if config.get("categorical_encoding", "onehot") == "onehot"
         else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ]
    transformers = []
    if numeric_cols:
        transformers.append(("num", Pipeline(num_steps), numeric_cols))
    if categorical_cols:
        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))
    # One TF-IDF branch per text column (a vectorizer handles a single
    # document column); each gets its own vocabulary, fitted on train only.
    # Transformer names must not contain "__" (sklearn rule), so the column
    # name is sanitised; a numeric suffix breaks ties if two columns
    # sanitise to the same name.
    _seen: set[str] = set()
    for i, c in enumerate(text_cols or []):
        tname = f"tfidf_{str(c).replace('__', '_')}"
        if tname in _seen:
            tname = f"{tname}_{i}"
        _seen.add(tname)
        transformers.append((tname, _tfidf_pipeline(config, min_df), c))
    if not transformers:
        raise ValueError("No feature columns left after dropping the target.")
    return ColumnTransformer(transformers)


def _iqr_bounds(df: pd.DataFrame, cols: list[str]) -> dict[str, tuple[float, float]]:
    bounds = {}
    for c in cols:
        s = df[c].dropna()
        if len(s) == 0:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        bounds[c] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return bounds


def _class_counts(y: pd.Series) -> dict[str, int]:
    """JSON-safe class counts (keys as strings — labels may be str or int)."""
    return {str(k): int(v) for k, v in y.value_counts().items()}


def _balance_train(X_train: pd.DataFrame, y_train: pd.Series, mode: str,
                   random_state: int) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Dataset Guard (Phase C) — balance the TRAIN split only, after the
    split. Generic: any number of classes, any imbalance ratio, no
    hardcoded class names or counts. Undersample downsamples every class
    to the minority count; oversample keeps every original row and adds
    randomly duplicated rows until every class reaches the majority count
    (random oversampling via sklearn resample — no new dependency).
    Returns (X_train, y_train, info). The returned frame has a fresh
    RangeIndex: duplicated rows share original indices, and downstream
    steps (outlier masks, positional indexing) need unique indices.
    Balancing is deterministic for a fixed random_state."""
    counts = y_train.value_counts()
    info: dict = {
        "mode": mode,
        "applied": False,
        "note": "",
        "counts_before": _class_counts(y_train),
        "counts_after": _class_counts(y_train),
    }
    if len(counts) < 2:
        info["note"] = "Single class in train — balancing skipped."
        return X_train, y_train, info
    target = int(counts.min()) if mode == "undersample" else int(counts.max())
    parts_x: list[pd.DataFrame] = []
    parts_y: list[pd.Series] = []
    for i, (cls, cnt) in enumerate(counts.items()):
        mask = y_train == cls
        xc, yc = X_train[mask], y_train[mask]
        if mode == "undersample" and cnt > target:
            xc, yc = resample(xc, yc, n_samples=target, replace=False,
                              random_state=random_state + i)
        elif mode == "oversample" and cnt < target:
            extra_x, extra_y = resample(xc, yc, n_samples=target - int(cnt),
                                        replace=True, random_state=random_state + i)
            xc = pd.concat([xc, extra_x])
            yc = pd.concat([yc, extra_y])
        parts_x.append(xc)
        parts_y.append(yc)
    x_bal = pd.concat(parts_x).reset_index(drop=True)
    y_bal = pd.concat(parts_y).reset_index(drop=True)
    info["applied"] = True
    info["counts_after"] = _class_counts(y_bal)
    info["note"] = (
        f"Train-only balancing after split ({mode}): "
        f"train classes {info['counts_before']} -> {info['counts_after']}; "
        f"test set untouched."
    )
    return x_bal, y_bal, info


# Dense-element cap for SMOTE densification: a sparse TF-IDF matrix is only
# densified when the resulting dense array stays under ~40 MB (5M float64).
SMOTE_MAX_DENSE_ELEMENTS = 5_000_000


def _smote_train(X_train_t, y_train: pd.Series, random_state: int):
    """SMOTE balancing on the ENCODED train matrix (smart features, Nov 2026).

    Unlike under/oversample (which run on the raw frame before encoding),
    SMOTE needs numbers — so it runs after the ColumnTransformer, on the
    train matrix only, before feature selection. Same info shape as
    _balance_train. Sparse TF-IDF output is densified only when small
    enough; otherwise SMOTE is skipped with a clear note (use oversample
    instead). k_neighbors adapts to small minority classes.
    Returns (X_res, y_res Series, info)."""
    info: dict = {
        "mode": "smote",
        "applied": False,
        "note": "",
        "counts_before": _class_counts(y_train),
        "counts_after": _class_counts(y_train),
    }
    if not SMOTE_AVAILABLE:
        info["note"] = "SMOTE requested but imbalanced-learn is not installed (pip install imbalanced-learn) — no balancing applied."
        return X_train_t, y_train, info
    counts = y_train.value_counts()
    if len(counts) < 2:
        info["note"] = "Single class in train — balancing skipped."
        return X_train_t, y_train, info
    minority = int(counts.min())
    if minority < 2:
        info["note"] = "SMOTE skipped: minority class has fewer than 2 samples."
        return X_train_t, y_train, info
    X = X_train_t
    if sparse.issparse(X):
        if X.shape[0] * X.shape[1] > SMOTE_MAX_DENSE_ELEMENTS:
            info["note"] = ("SMOTE skipped: TF-IDF matrix is sparse and too large to densify — "
                            "use oversample instead.")
            return X_train_t, y_train, info
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    k = min(5, minority - 1)
    X_res, y_res = SMOTE(random_state=random_state, k_neighbors=k).fit_resample(X, y_train)
    y_res = pd.Series(y_res)
    info["applied"] = True
    info["counts_after"] = _class_counts(y_res)
    info["note"] = (
        f"Train-only balancing after split (smote): "
        f"train classes {info['counts_before']} -> {info['counts_after']}; "
        f"test set untouched."
    )
    return X_res, y_res, info


def preprocess_dataframe(df: pd.DataFrame, config: dict) -> dict:
    target = config["target_column"]
    if target not in df.columns:
        raise ValueError(f"Target column not found: {target}")
    task = config.get("task", "classification")
    work = df.copy()
    rows_before = len(work)
    # Blank strings are missing data ("" / " " in a charges column means
    # the value is absent, not a real category). Normalise them to NaN so
    # missing counts are honest and the imputers can handle them.
    work = normalize_blank_strings(work)
    # Numeric-like text columns are really numbers stored as text (a
    # charges column with blank strings): coerce them to numeric so they
    # are imputed + scaled like any numeric column instead of one-hot
    # encoded into thousands of categories. Non-parseable values become
    # NaN and are imputed. Generic — any column, any dataset.
    work, converted_to_numeric = convert_numeric_like_columns(work)
    # High-cardinality guard decision — computed HERE (before dedup) so
    # dedup can ignore these columns too: an id column carries no feature
    # information, so it must not mask duplicate rows, exactly like the
    # index-like columns in Phase A. The same list is reused below when
    # the columns are dropped from the features, so the summary stays
    # consistent. Free-text columns are exempt (TF-IDF, not one-hot).
    max_onehot = int(config.get("max_onehot_categories", DEFAULT_MAX_ONEHOT_CATEGORIES) or DEFAULT_MAX_ONEHOT_CATEGORIES)
    if max_onehot < 2:
        raise ValueError(f"max_onehot_categories must be >= 2, got {max_onehot}")
    guard_dropped = high_cardinality_columns(work.drop(columns=[target]), max_onehot)
    guard_dropped_names = {e["column"] for e in guard_dropped}
    duplicates_dropped = 0
    # Dataset Guard (Phase A) — smart dedup: index-like columns (Unnamed: *,
    # monotonic unique integers) carry no row information, so they are
    # excluded from the duplicate comparison; rows that differ only by their
    # row index count as duplicates. Guard-dropped columns are excluded
    # too, for the same reason (they are dropped from the features below).
    # Duplicate values inside text-like columns are counted and reported
    # (low-cardinality categoricals are excluded — repeats there are normal).
    dup_text_values = duplicate_text_values(work)
    dedup_ignored_columns: list[str] = []
    if config.get("drop_duplicates", True):
        dedup_ignored_columns = index_like_columns(work)
        subset = [c for c in work.columns
                  if c not in dedup_ignored_columns and c not in guard_dropped_names]
        before = len(work)
        if subset:
            work = work.drop_duplicates(subset=subset)
        duplicates_dropped = before - len(work)
    if target not in work.columns:
        raise ValueError("Target column missing after cleaning.")
    # Drop rows where the target itself is missing (cannot train on them)
    target_missing_dropped = int(work[target].isna().sum())
    work = work.dropna(subset=[target])

    # Dataset Guard (Phase A) — leakage scan: flags features that alone
    # predict the target almost perfectly (warning only, nothing is dropped).
    leakage = scan_leakage(work, target, task)

    X = work.drop(columns=[target])
    y = work[target]
    # Dataset Guard (Phase B) — free-text routing. Detection is generic
    # (object dtype, high cardinality and/or long average length); the
    # routing choice comes from config and defaults to TF-IDF:
    #   tfidf  — text columns go through TfidfVectorizer (default)
    #   onehot — text columns stay categorical (old behaviour)
    #   drop   — text columns are removed from the features entirely
    text_handling = config.get("text_handling", "tfidf")
    if text_handling not in ("tfidf", "onehot", "drop"):
        raise ValueError(f"Unknown text_handling: {text_handling}")
    detected_text = detect_text_columns(X)
    dropped_text: list[str] = []
    if text_handling == "drop":
        dropped_text = detected_text
        X = X.drop(columns=detected_text)
    text_cols = detected_text if text_handling == "tfidf" else []
    if text_cols:
        # Missing text is an empty document. Done on the frame (not inside
        # the fitted pipeline) so the pipeline stays sklearn-only and the
        # saved pipeline.joblib loads in the standalone deployment app.
        X.loc[:, text_cols] = X[text_cols].fillna("")
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.select_dtypes(exclude=[np.number]).columns.tolist() if c not in text_cols]

    # High-cardinality guard — a categorical column with more distinct
    # values than max_onehot_categories is DROPPED from the features
    # instead of one-hot encoded (an id-like column with 5,000 values
    # would otherwise become 5,000 features of pure memorisation, and the
    # saved train.csv would balloon to hundreds of MB). The drop is
    # recorded visibly in the summary — never silent. Free-text columns
    # are exempt: they go to TF-IDF (vocabulary already capped), not
    # one-hot. The target is never a candidate (already excluded above).
    # The drop list was computed before dedup (see above) and is reused
    # here so dedup and the feature list agree.
    dropped_high_cardinality = [
        e for e in guard_dropped
        if e["column"] in categorical_cols
    ]
    if dropped_high_cardinality:
        drop_names = [e["column"] for e in dropped_high_cardinality]
        X = X.drop(columns=drop_names)
        categorical_cols = [c for c in categorical_cols if c not in set(drop_names)]

    test_size = float(config.get("test_size", 0.2))
    random_state = int(config.get("random_state", 42))
    stratify = y if (config.get("stratify", True) and task == "classification" and y.nunique() > 1) else None
    # Stratify needs at least 2 samples per class in the smallest class for a split
    if stratify is not None and y.value_counts().min() < 2:
        stratify = None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    # Dataset Guard (Phase C) — class balancing, TRAIN ONLY, AFTER the
    # split. The test set is never touched: balancing before the split
    # would leak duplicated rows across train/test. Classification only;
    # regression ignores the option with a note.
    balance_mode = config.get("balance", "none")
    if balance_mode not in ("none", "undersample", "oversample", "smote"):
        raise ValueError(f"Unknown balance: {balance_mode}")
    # Class counts are only meaningful for classification; regression has
    # a continuous target (80 unique values would bloat the summary).
    train_counts = _class_counts(y_train) if task == "classification" else {}
    balance_info: dict = {
        "mode": balance_mode,
        "applied": False,
        "note": "No balancing requested.",
        "counts_before": train_counts,
        "counts_after": train_counts,
    }
    test_class_counts = _class_counts(y_test) if task == "classification" else {}
    if balance_mode != "none":
        if task != "classification":
            balance_info["note"] = "Balance ignored: regression task has no classes."
        elif balance_mode == "smote":
            # SMOTE needs the ENCODED matrix — it runs after fit_transform
            # below (see _smote_train). Nothing to do on the raw frame.
            balance_info["note"] = "SMOTE balancing applies after encoding (see below)."
        else:
            X_train, y_train, balance_info = _balance_train(
                X_train, y_train, balance_mode, random_state)

    # Outlier handling — bounds computed from TRAIN only
    outlier_mode = config.get("outlier_handling", "none")
    outliers_clipped_or_dropped = 0
    if outlier_mode in ("clip", "drop") and numeric_cols:
        bounds = _iqr_bounds(X_train, numeric_cols)
        if outlier_mode == "clip":
            for c, (lo, hi) in bounds.items():
                outliers_clipped_or_dropped += int(((X_train[c] < lo) | (X_train[c] > hi)).sum() + ((X_test[c] < lo) | (X_test[c] > hi)).sum())
                X_train[c] = X_train[c].clip(lo, hi)
                X_test[c] = X_test[c].clip(lo, hi)
        else:  # drop — only train rows are dropped; test rows are kept (they are unseen data)
            mask = pd.Series(True, index=X_train.index)
            for c, (lo, hi) in bounds.items():
                mask &= (X_train[c] >= lo) & (X_train[c] <= hi) | X_train[c].isna()
            dropped = int((~mask).sum())
            outliers_clipped_or_dropped = dropped
            X_train, y_train = X_train[mask], y_train[mask]

    # Fit on TRAIN only (leakage-free). TF-IDF vocabularies come from the
    # train split alone — a word that appears only in test is not in the
    # vocabulary and is ignored at transform time.
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, config, text_cols=text_cols)
    try:
        X_train_t = preprocessor.fit_transform(X_train)
    except ValueError as e:
        # Tiny train split where every term is unique: min_df=2 prunes the
        # whole vocabulary ("After pruning, no terms remain"). Retry once
        # with min_df=1 instead of failing the whole preprocess run.
        if text_cols and "no terms remain" in str(e):
            preprocessor = build_preprocessor(numeric_cols, categorical_cols, config, text_cols=text_cols, min_df=1)
            X_train_t = preprocessor.fit_transform(X_train)
        else:
            raise
    X_test_t = preprocessor.transform(X_test)

    # SMOTE (smart features, Nov 2026) — runs on the ENCODED train matrix,
    # after the transformer and before feature selection. Train only; the
    # test matrix is never touched.
    if balance_mode == "smote":
        if task != "classification":
            balance_info["note"] = "Balance ignored: regression task has no classes."
        else:
            X_train_t, y_train, balance_info = _smote_train(X_train_t, y_train, random_state)

    # Feature names after transform
    try:
        feature_names = list(preprocessor.get_feature_names_out())
    except Exception:
        feature_names = [f"feature_{i}" for i in range(X_train_t.shape[1])]

    # TF-IDF vocabulary size (exact, from the fitted vectorizers)
    tfidf_features = 0
    if text_cols:
        for name, trans in preprocessor.named_transformers_.items():
            if name.startswith("tfidf_"):
                tfidf_features += len(trans.named_steps["tfidf"].vocabulary_)

    # Optional feature selection — fit on TRAIN only
    kbest_k = int(config.get("kbest_k", 0) or 0)
    selector = None
    if config.get("feature_selection") == "kbest" and kbest_k > 0 and X_train_t.shape[1] > kbest_k:
        score_fn = mutual_info_classif if task == "classification" else f_regression
        selector = SelectKBest(score_fn, k=min(kbest_k, X_train_t.shape[1]))
        X_train_t = selector.fit_transform(X_train_t, y_train)
        X_test_t = selector.transform(X_test_t)
        kept = selector.get_support(indices=True)
        feature_names = [feature_names[i] for i in kept]

    return {
        "preprocessor": preprocessor,
        "selector": selector,
        "X_train": X_train_t,
        "X_test": X_test_t,
        "y_train": y_train.to_numpy(),
        "y_test": y_test.to_numpy(),
        "feature_names": feature_names,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "text_columns": [str(c) for c in text_cols],
        "tfidf_features": int(tfidf_features),
        "summary": {
            "rows_before": int(rows_before),
            "rows_after_cleaning": int(len(work)),
            "duplicates_dropped": int(duplicates_dropped),
            "dedup_ignored_columns": [str(c) for c in dedup_ignored_columns],
            "duplicate_text_values": dup_text_values,
            "leakage_flags": leakage["flags"],
            "leakage_checked_columns": int(leakage["checked_columns"]),
            "converted_to_numeric": converted_to_numeric,
            "max_onehot_categories": int(max_onehot),
            "dropped_high_cardinality_columns": dropped_high_cardinality,
            "text_columns": [str(c) for c in detected_text],
            "text_handling": text_handling,
            "tfidf_max_features": int(config.get("tfidf_max_features", 1000) or 1000),
            "tfidf_features": int(tfidf_features),
            "dropped_text_columns": [str(c) for c in dropped_text],
            "balance": balance_info["mode"],
            "balance_note": balance_info["note"],
            "train_class_counts_before": balance_info["counts_before"],
            "train_class_counts_after": balance_info["counts_after"],
            "test_class_counts": test_class_counts,
            "target_missing_dropped": int(target_missing_dropped),
            "outliers_handled": int(outliers_clipped_or_dropped),
            "train_rows": int(X_train_t.shape[0]),
            "test_rows": int(X_test_t.shape[0]),
            "n_features": int(X_train_t.shape[1]),
            "feature_names": feature_names,
            "target_column": target,
            "task": task,
            "test_size": test_size,
            "stratified": bool(stratify is not None),
            "leakage_note": "Pipeline fitted on TRAIN split only; test split only transformed.",
        },
    }
