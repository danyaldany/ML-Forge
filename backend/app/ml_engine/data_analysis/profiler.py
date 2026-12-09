"""Phase 4 — Dataset Intelligence / EDA. Real pandas computation only, no fake numbers.

Reads CSV / Excel / JSON into a DataFrame and returns a JSON-safe profile:
shape, columns/dtypes, missing values, duplicates, numeric summaries,
categorical distributions, IQR outliers, correlation (numeric only).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.ml_engine.data_analysis.leakage import DEFAULT_MAX_ONEHOT_CATEGORIES
from app.ml_engine.data_analysis.leakage import convert_numeric_like_columns as _convert_numeric_like
from app.ml_engine.data_analysis.leakage import detect_text_columns as _detect_text_columns
from app.ml_engine.data_analysis.leakage import duplicate_text_values as _duplicate_text_values
from app.ml_engine.data_analysis.leakage import high_cardinality_columns as _high_cardinality_columns
from app.ml_engine.data_analysis.leakage import normalize_blank_strings as _normalize_blank_strings


MAX_ROWS = 200_000


def load_dataframe(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(p)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(p)
    elif suffix == ".json":
        df = pd.read_json(p)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    if len(df) > MAX_ROWS:
        df = df.head(MAX_ROWS)
    # Blank / whitespace-only strings are missing data, not values — so the
    # profile's missing counts are honest (e.g. 11 blank TotalCharges
    # strings count as 11 missing, not 0). The file on disk is untouched.
    return _normalize_blank_strings(df)


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return f if np.isfinite(f) else None
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def profile_dataframe(df: pd.DataFrame) -> dict:
    # Normalise blanks (idempotent — load_dataframe already does this for
    # files, but profile_dataframe can also be called with a raw frame).
    df = _normalize_blank_strings(df)
    # Numeric-like text columns are really numbers (e.g. a charges column
    # stored as text with blank strings): profile them as numeric so the
    # summary, correlation and missing counts describe the real column.
    df, converted_to_numeric = _convert_numeric_like(df)
    # High-cardinality categoricals (ids, near-unique codes) would explode
    # into thousands of one-hot features at preprocess time — flag them
    # here so the user sees the warning before preprocessing.
    high_cardinality = _high_cardinality_columns(df, DEFAULT_MAX_ONEHOT_CATEGORIES)

    rows, cols = df.shape
    numeric = df.select_dtypes(include=[np.number])
    categorical = df.select_dtypes(exclude=[np.number])

    # Missing
    missing = {str(c): int(df[c].isna().sum()) for c in df.columns}
    missing_pct = {str(c): round(float(df[c].isna().mean() * 100), 2) for c in df.columns}

    # Duplicates (full-row)
    dup_rows = int(df.duplicated().sum())
    # Dataset Guard (Phase A) — duplicate values inside text-like columns
    # (free text with many distinct values; low-cardinality categoricals
    # repeat values by nature and are excluded).
    dup_text = _duplicate_text_values(df)
    # Dataset Guard (Phase B) — free-text columns (TF-IDF candidates)
    text_cols = _detect_text_columns(df)

    # Numeric summary + IQR outliers
    numeric_summary = {}
    outliers = {}
    for c in numeric.columns:
        s = numeric[c].dropna()
        if len(s) == 0:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers[str(c)] = int(((s < lo) | (s > hi)).sum())
        numeric_summary[str(c)] = {
            "mean": _clean(s.mean()),
            "median": _clean(s.median()),
            "std": _clean(s.std()),
            "min": _clean(s.min()),
            "max": _clean(s.max()),
            "q1": q1,
            "q3": q3,
        }

    # Categorical: top values (max 10 per column)
    categorical_dist: dict[str, dict] = {}
    for c in categorical.columns:
        vc = df[c].dropna().astype(str).value_counts().head(10)
        categorical_dist[str(c)] = {str(k): int(v) for k, v in vc.items()}

    # Correlation (numeric only, at least 2 numeric cols)
    correlation: dict[str, dict[str, float | None]] = {}
    if numeric.shape[1] >= 2:
        corr = numeric.corr(numeric_only=True)
        for a in corr.columns:
            correlation[str(a)] = {str(b): (_clean(corr.loc[a, b]) if pd.notna(corr.loc[a, b]) else None) for b in corr.columns}

    # Data-quality checks (plain, verifiable statements)
    checks = []
    if any(v > 0 for v in missing.values()):
        checks.append(f"{sum(1 for v in missing.values() if v > 0)} column(s) have missing values.")
    else:
        checks.append("No missing values.")
    checks.append(f"{dup_rows} duplicate row(s)." if dup_rows else "No duplicate rows.")
    if dup_text:
        checks.append(f"{sum(dup_text.values())} duplicate value(s) inside text column(s): {dup_text}.")
    if text_cols:
        checks.append(f"Free-text column(s) detected (TF-IDF candidates): {text_cols}.")
    if converted_to_numeric:
        names = ", ".join(f"{e['column']} ({e['parse_rate'] * 100:.0f}% parseable as numbers)" for e in converted_to_numeric)
        checks.append(f"Numeric-like text column(s) treated as numbers: {names}.")
    if high_cardinality:
        names = ", ".join(f"{e['column']} ({e['distinct_values']} distinct values)" for e in high_cardinality)
        checks.append(f"High-cardinality column(s) — will be DROPPED at preprocessing (one-hot would explode): {names}.")
    if outliers and sum(outliers.values()) > 0:
        checks.append(f"{sum(outliers.values())} IQR outlier value(s) in numeric columns.")
    else:
        checks.append("No IQR outliers in numeric columns.")

    return {
        "shape": {"rows": int(rows), "columns": int(cols)},
        "columns": [{"name": str(c), "dtype": str(df[c].dtype), "missing": missing[str(c)], "missing_pct": missing_pct[str(c)], "unique": int(df[c].nunique(dropna=True))} for c in df.columns],
        "missing": missing,
        "missing_pct": missing_pct,
        "duplicate_rows": dup_rows,
        "duplicate_text_values": dup_text,
        "text_columns": text_cols,
        "converted_to_numeric": converted_to_numeric,
        "high_cardinality_columns": high_cardinality,
        "numeric_summary": numeric_summary,
        "outliers_iqr": outliers,
        "categorical_distribution": categorical_dist,
        "correlation": correlation,
        "quality_checks": checks,
    }


def profile_file(path: str | Path) -> dict:
    return profile_dataframe(load_dataframe(path))


def preview_rows(path: str | Path, limit: int = 10) -> list[dict]:
    df = load_dataframe(path)
    limit = max(1, min(limit, 100))
    out = df.head(limit).replace({np.nan: None}).to_dict(orient="records")
    # JSON-safe
    return json.loads(json.dumps(out, default=str))


def eda_report_markdown(name: str, profile: dict) -> str:
    lines = [f"# EDA Report — {name}", "", f"Rows: **{profile['shape']['rows']}**  Columns: **{profile['shape']['columns']}**", ""]
    lines.append("## Columns")
    for c in profile["columns"]:
        lines.append(f"- `{c['name']}` ({c['dtype']}) — missing {c['missing']} ({c['missing_pct']}%)")
    lines.append("")
    lines.append("## Quality checks")
    for q in profile["quality_checks"]:
        lines.append(f"- {q}")
    lines.append("")
    lines.append("## Numeric summary")
    for col, s in profile["numeric_summary"].items():
        lines.append(f"- `{col}`: mean {s['mean']}, median {s['median']}, std {s['std']}, min {s['min']}, max {s['max']}, IQR outliers {profile['outliers_iqr'].get(col, 0)}")
    lines.append("")
    lines.append("## Categorical distribution (top 10)")
    for col, dist in profile["categorical_distribution"].items():
        lines.append(f"- `{col}`: {dist}")
    lines.append("")
    lines.append("_Generated by MLForge AI — real pandas computation, no fabricated values._")
    return "\n".join(lines)
