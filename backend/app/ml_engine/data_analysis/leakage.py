"""Dataset Guard — Phase A: leakage scan + index-like column detection.

Generic by design: no hardcoded column names, no dataset-specific logic.
Works on ANY dataset and ANY target column.

Leakage scan
------------
At preprocess time, when the target is known, every candidate feature is
checked for how well it ALONE predicts the target:

- exact copy: the feature's values equal the target's values row for row
  (e.g. a string copy of the target column).
- mutual information: for low-cardinality features (<= 50 distinct values,
  any dtype) the normalized mutual information with the target. A score of
  1.0 means the feature value determines the target exactly (e.g. a 0/1
  recode of a ham/spam target).
- correlation: for high-cardinality numeric features, the absolute Pearson
  correlation with the target codes (classification) or the numeric target
  (regression).

A feature is flagged when its score is >= LEAKAGE_THRESHOLD (0.99).
Flags are WARNINGS only — nothing is silently dropped. The user decides
whether to remove the column before training.

Index-like columns
------------------
Columns that carry no information about the rows themselves, only their
position: pandas index columns saved as ``Unnamed: 0``, ``Unnamed: 1`` ...
and integer columns that are strictly monotonic with all-unique values
(0, 1, 2, ...). These are excluded both from the leakage candidates and
from the duplicate comparison (smart dedup), so rows that differ only by
their row index count as duplicates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

LEAKAGE_THRESHOLD = 0.99
MAX_CATEGORICAL_CARDINALITY = 50
TEXT_LIKE_MIN_UNIQUE = 20

# High-cardinality guard (Dataset Guard follow-up, Nov 2026): a categorical
# column with more distinct values than this is dropped from the features
# instead of one-hot encoded (an id-like column with 5,000 values would
# otherwise become 5,000 features of pure memorisation). Same default as
# MAX_CATEGORICAL_CARDINALITY above, by design.
DEFAULT_MAX_ONEHOT_CATEGORIES = 50

# Blank-string handling (same follow-up): an object column whose
# non-missing values parse as numbers at or above this rate is really a
# numeric column stored as text (e.g. TotalCharges with blank strings),
# not a categorical.
NUMERIC_LIKE_MIN_PARSE_RATE = 0.90

# Dataset Guard (Phase B) — free-text detection. A column is treated as
# free text when it is object dtype AND (many distinct values with a real
# average length, OR very long values even with fewer distinct values).
# Short high-cardinality codes (SKUs, ids: 5000 unique values, avg length 8)
# stay categorical; long messages (avg length ~1000) are text.
TEXT_MIN_UNIQUE = 50
TEXT_MIN_AVG_LEN = 20
TEXT_LONG_AVG_LEN = 50


def normalize_blank_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Empty / whitespace-only strings in object columns are missing data,
    not real values. Replace them with NaN so missing counts are honest
    and the existing median/most-frequent imputers can handle them.
    Returns a copy; the file on disk is never modified. Idempotent."""
    out = df.copy()
    for c in out.select_dtypes(include=["object"]).columns:
        s = out[c]
        mask = s.notna() & (s.astype(str).str.strip() == "")
        if bool(mask.any()):
            out.loc[mask, c] = np.nan
    return out


def detect_numeric_like_columns(df: pd.DataFrame,
                                min_parse_rate: float = NUMERIC_LIKE_MIN_PARSE_RATE) -> list[dict]:
    """Object columns that are really numbers stored as text.

    Generic rule, no hardcoded names: after blank strings are normalised
    to NaN, a column counts as numeric-like when >= min_parse_rate of its
    non-missing values parse as numbers. "Yes"/"No" parses at 0% and stays
    categorical; a charges column with a few stray strings parses at ~99%
    and becomes numeric (the stray values become NaN and are imputed).
    Returns [{"column", "parse_rate", "n_values"}] (n_values = non-missing
    count). Columns with no non-missing values are skipped."""
    out: list[dict] = []
    for c in df.select_dtypes(include=["object"]).columns:
        s = df[c]
        non_missing = s.dropna()
        if len(non_missing) == 0:
            continue
        parsed = pd.to_numeric(non_missing, errors="coerce")
        rate = float(parsed.notna().mean())
        if rate >= min_parse_rate:
            out.append({
                "column": str(c),
                "parse_rate": round(rate, 4),
                "n_values": int(len(non_missing)),
            })
    return out


def convert_numeric_like_columns(df: pd.DataFrame,
                                 min_parse_rate: float = NUMERIC_LIKE_MIN_PARSE_RATE) -> tuple[pd.DataFrame, list[dict]]:
    """Coerce numeric-like object columns to numbers (non-parseable values
    become NaN and are imputed like other missing values). Returns the
    converted frame and the detection info from detect_numeric_like_columns."""
    info = detect_numeric_like_columns(df, min_parse_rate)
    if not info:
        return df, info
    out = df.copy()
    for entry in info:
        out[entry["column"]] = pd.to_numeric(out[entry["column"]], errors="coerce")
    return out, info


def high_cardinality_columns(df: pd.DataFrame, max_categories: int = DEFAULT_MAX_ONEHOT_CATEGORIES) -> list[dict]:
    """Object columns with more distinct values than max_categories.

    These are the columns the one-hot guard drops (ids, near-unique codes).
    Free-text columns are NOT listed here — they are routed to TF-IDF by
    detect_text_columns, not one-hot encoded, so the guard does not apply
    to them. Returns [{"column", "distinct_values"}]."""
    text_cols = set(detect_text_columns(df))
    out: list[dict] = []
    for c in df.select_dtypes(include=["object"]).columns:
        if str(c) in text_cols:
            continue
        n = int(df[c].nunique(dropna=True))
        if n > max_categories:
            out.append({"column": str(c), "distinct_values": n})
    return out


def index_like_columns(df: pd.DataFrame) -> list[str]:
    """Columns that are just row positions, not real features."""
    out: list[str] = []
    for c in df.columns:
        if str(c).startswith("Unnamed:"):
            out.append(c)
            continue
        s = df[c]
        if pd.api.types.is_integer_dtype(s.dtype):
            vals = s.dropna()
            if len(vals) > 1 and len(vals) == len(df) and vals.is_monotonic_increasing and vals.nunique() == len(vals):
                out.append(c)
    return out


def text_like_columns(df: pd.DataFrame) -> list[str]:
    """Object columns with many distinct values — free-text-like columns.

    Low-cardinality categoricals (plan, gender, ...) repeat values by
    nature, so duplicate values in them are normal and are NOT counted.
    """
    return [
        str(c)
        for c in df.select_dtypes(include=["object"]).columns
        if df[c].nunique() > TEXT_LIKE_MIN_UNIQUE
    ]


def detect_text_columns(df: pd.DataFrame) -> list[str]:
    """Object columns that look like free text (Phase B — TF-IDF routing).

    Generic rule, no hardcoded names: an object column is free text when it
    has many distinct values with a real average length (> 50 distinct AND
    average length > 20), OR when values are very long on average (> 50
    chars) even with fewer distinct values. Low-cardinality categoricals
    (plan, gender) and short high-cardinality codes (SKUs, ids) are NOT
    text — they stay on the normal categorical path.
    """
    out: list[str] = []
    for c in df.select_dtypes(include=["object"]).columns:
        s = df[c].dropna().astype(str)
        if len(s) == 0:
            continue
        nunique = int(s.nunique())
        avg_len = float(s.str.len().mean())
        if (nunique > TEXT_MIN_UNIQUE and avg_len > TEXT_MIN_AVG_LEN) or avg_len > TEXT_LONG_AVG_LEN:
            out.append(str(c))
    return out


def duplicate_text_values(df: pd.DataFrame) -> dict[str, int]:
    """Count of duplicated values inside each text-like column (0 if none)."""
    out: dict[str, int] = {}
    for c in text_like_columns(df):
        n = int(df[c].duplicated().sum())
        if n > 0:
            out[c] = n
    return out


def _nmi(x: pd.Series, y: pd.Series) -> float:
    """Normalized mutual information between two series (0..1)."""
    mask = x.notna() & y.notna()
    if mask.sum() < 10:
        return 0.0
    xv = pd.factorize(x[mask])[0]
    yv = pd.factorize(y[mask])[0]
    if len(np.unique(xv)) <= 1 or len(np.unique(yv)) <= 1:
        return 0.0
    return float(normalized_mutual_info_score(xv, yv))


def _pearson(x: pd.Series, y: pd.Series) -> float:
    """Absolute Pearson correlation on pairwise-complete rows (0 if undefined)."""
    x = pd.to_numeric(x, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")
    mask = x.notna() & y.notna()
    if mask.sum() < 10:
        return 0.0
    xv, yv = x[mask], y[mask]
    if xv.nunique() <= 1 or yv.nunique() <= 1:
        return 0.0
    c = float(np.corrcoef(xv, yv)[0, 1])
    return abs(c) if np.isfinite(c) else 0.0


def scan_leakage(df: pd.DataFrame, target: str, task: str = "classification") -> dict:
    """Scan every candidate feature for near-perfect prediction of the target.

    Returns {"flags": [...], "checked_columns": int, "ignored_index_columns": [...]}.
    Each flag: {"column", "score", "method", "reason"}.
    """
    ignored = index_like_columns(df)
    if target not in df.columns:
        return {"flags": [], "checked_columns": 0, "ignored_index_columns": [str(c) for c in ignored]}
    y = df[target]
    if y.nunique(dropna=True) <= 1:
        return {"flags": [], "checked_columns": 0, "ignored_index_columns": [str(c) for c in ignored]}

    candidates = [c for c in df.columns if c != target and c not in ignored]
    y_codes = pd.Series(pd.factorize(y)[0], index=df.index)
    y_str = y.astype(str)
    flags: list[dict] = []

    for c in candidates:
        s = df[c]
        col = str(c)
        # 1) Exact copy of the target (any dtype, values equal row for row).
        if s.astype(str).equals(y_str):
            flags.append({
                "column": col,
                "score": 1.0,
                "method": "exact_copy",
                "reason": f"'{col}' has exactly the same values as the target '{target}' — it is a copy of the target, not a real feature.",
            })
            continue
        # 2) Low-cardinality feature: normalized mutual information.
        if s.nunique(dropna=True) <= MAX_CATEGORICAL_CARDINALITY:
            score = _nmi(s, y)
            if score >= LEAKAGE_THRESHOLD:
                flags.append({
                    "column": col,
                    "score": round(score, 4),
                    "method": "mutual_information",
                    "reason": f"'{col}' almost perfectly determines the target '{target}' (mutual information {score:.2f}) — likely a recode of the target.",
                })
            continue
        # 3) High-cardinality numeric feature: Pearson correlation.
        if pd.api.types.is_numeric_dtype(s.dtype):
            score = _pearson(s, y_codes if task == "classification" else y)
            if score >= LEAKAGE_THRESHOLD:
                flags.append({
                    "column": col,
                    "score": round(score, 4),
                    "method": "correlation",
                    "reason": f"'{col}' is almost perfectly correlated with the target '{target}' (|r| {score:.2f}) — likely derived from the target.",
                })
        # High-cardinality non-numeric features (free text, ids) cannot be
        # checked this way and are skipped — they are not leakage detectors.

    return {
        "flags": flags,
        "checked_columns": len(candidates),
        "ignored_index_columns": [str(c) for c in ignored],
    }
