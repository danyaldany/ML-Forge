"""Smart features (Nov 2026) — One-click dataset fix.

Analyses a dataset with the existing Dataset Guard helpers and proposes a
list of GENERIC fixes (any dataset, any column/target — no hardcoded names):
  * drop index-like columns (Unnamed: *, monotonic unique integers)
  * drop leakage columns — one fix per flagged column, WARNING only in the
    preview; the user can uncheck any of them (never silently dropped)
  * convert numeric-like text columns to numbers
  * drop high-cardinality (id-like) columns
  * drop exact duplicate rows (same smart-dedup subset as preprocessing)
  * class balancing — explicit opt-in choice in the preview (default off)

The preview is computed first and shown to the user; applying the fixes
creates a NEW cleaned dataset (the original file and row are untouched).
Reuses the guard code in leakage.py and the train-only balancing helper in
pipeline.py instead of reimplementing them.
"""
from __future__ import annotations

import pandas as pd

from app.ml_engine.data_analysis.leakage import (
    DEFAULT_MAX_ONEHOT_CATEGORIES,
    convert_numeric_like_columns,
    high_cardinality_columns,
    index_like_columns,
    normalize_blank_strings,
    scan_leakage,
)
from app.ml_engine.preprocessing.pipeline import _balance_train

BALANCE_CHOICES = ("none", "undersample", "oversample")


def analyze_fixes(df: pd.DataFrame, target: str, task: str = "classification",
                  max_onehot_categories: int = DEFAULT_MAX_ONEHOT_CATEGORIES) -> dict:
    """Propose fixes for a dataframe. Returns a preview dict with one entry
    per fix: {"id", "title", "detail", "reason", "selected", "warning"} plus
    row/column counts before and after (estimates, balance excluded)."""
    if target not in df.columns:
        raise ValueError(f"Target column not found: {target}")
    # Mirror the preprocessing pipeline order: blanks -> numeric-like
    # conversion FIRST, then guard/dedup/leakage. (Converting first matters:
    # a charges column stored as text looks high-cardinality while it is
    # still text — after conversion it is numeric and must NOT be proposed
    # for dropping.)
    work = normalize_blank_strings(df.copy())
    work, numeric_like = convert_numeric_like_columns(work)
    rows_before = int(len(work))
    cols_before = int(len(work.columns))
    fixes: list[dict] = []

    # 1) Index-like columns — carry no row information, only position.
    # The target itself is never a candidate (a monotonic integer target
    # is still the thing to predict).
    index_cols = [c for c in index_like_columns(work) if c != target]
    if index_cols:
        fixes.append({
            "id": "drop_index_columns",
            "title": "Drop index columns",
            "detail": f"Columns: {', '.join(str(c) for c in index_cols)}",
            "reason": "These columns only hold row numbers (e.g. Unnamed: 0) — they carry no information about the rows.",
            "selected": True,
            "warning": False,
            "columns": [str(c) for c in index_cols],
        })

    # 2) Leakage columns — one fix per flagged column, user can uncheck.
    leakage = scan_leakage(work, target, task)
    for flag in leakage["flags"]:
        fixes.append({
            "id": f"drop_leakage:{flag['column']}",
            "title": f"Drop leakage column: {flag['column']}",
            "detail": f"Score {flag['score']} ({flag['method']}) — {flag['reason']}",
            "reason": "This column almost perfectly predicts the target, so a model trained on it would show a fake perfect score. Uncheck to keep it.",
            "selected": True,
            "warning": True,
            "columns": [flag["column"]],
        })

    # 3) Numeric-like text columns — really numbers stored as text.
    # (Already converted above so the guard/dedup below see numbers.)
    if numeric_like:
        names = ", ".join(f"{e['column']} ({e['parse_rate'] * 100:.0f}% parseable)" for e in numeric_like)
        fixes.append({
            "id": "convert_numeric",
            "title": "Convert text columns to numbers",
            "detail": f"Columns: {names}",
            "reason": "These columns are numbers stored as text — converting them lets the model treat them as numbers instead of thousands of categories.",
            "selected": True,
            "warning": False,
            "columns": [e["column"] for e in numeric_like],
        })

    # 4) High-cardinality columns — the one-hot guard drops them anyway.
    hc = high_cardinality_columns(work.drop(columns=[target]), max_onehot_categories)
    if hc:
        names = ", ".join(f"{e['column']} ({e['distinct_values']} distinct)" for e in hc)
        fixes.append({
            "id": "drop_high_cardinality",
            "title": "Drop high-cardinality (ID-like) columns",
            "detail": f"Columns: {names}",
            "reason": "One-hot encoding these would create thousands of meaningless features. Preprocessing drops them anyway.",
            "selected": True,
            "warning": False,
            "columns": [e["column"] for e in hc],
        })

    # 5) Exact duplicate rows — same smart-dedup subset as preprocessing
    # (index-like + high-cardinality columns excluded from the comparison).
    guard_names = {e["column"] for e in hc}
    subset = [c for c in work.columns if c not in set(index_cols) and c not in guard_names]
    dup_count = int(work.duplicated(subset=subset).sum()) if subset else 0
    if dup_count > 0:
        fixes.append({
            "id": "drop_duplicates",
            "title": "Drop duplicate rows",
            "detail": f"{dup_count} duplicate row(s) will be removed.",
            "reason": "Exact duplicate rows add no information and can leak across the train/test split.",
            "selected": True,
            "warning": False,
            "columns": [],
        })

    # Row/column estimates if every selected fix is applied (balance excluded
    # — it is an opt-in choice handled separately in the preview). Only
    # DROP fixes remove columns — converting a column keeps it.
    dropped_cols = set()
    for f in fixes:
        if f["selected"] and (f["id"].startswith("drop_")):
            dropped_cols.update(f["columns"])
    rows_after = rows_before - (dup_count if any(f["id"] == "drop_duplicates" and f["selected"] for f in fixes) else 0)
    cols_after = cols_before - len([c for c in dropped_cols if c in work.columns])

    # 6) Class balance — opt-in only, default off. Counts shown so the user
    # can decide; nothing is applied unless they pick it in the preview.
    balance_info: dict = {"options": list(BALANCE_CHOICES), "selected": "none", "counts": {}}
    if task == "classification" and work[target].nunique(dropna=True) > 1:
        counts = {str(k): int(v) for k, v in work[target].value_counts(dropna=True).items()}
        balance_info["counts"] = counts
        minority = min(counts.values())
        majority = max(counts.values())
        balance_info["undersample_rows"] = int(minority * len(counts))
        balance_info["oversample_rows"] = int(majority * len(counts))
    return {
        "target_column": target,
        "task": task,
        "rows_before": rows_before,
        "columns_before": cols_before,
        "rows_after_estimate": int(rows_after),
        "columns_after_estimate": int(cols_after),
        "fixes": fixes,
        "balance": balance_info,
    }


def apply_fixes(df: pd.DataFrame, plan: dict, fix_ids: list[str],
                balance: str = "none", random_state: int = 42) -> tuple[pd.DataFrame, dict]:
    """Apply the selected fixes from a preview plan. Returns (cleaned df,
    applied summary). The input frame is never modified. Unknown fix ids
    raise ValueError; leakage fixes apply only if their id is selected."""
    if balance not in BALANCE_CHOICES:
        raise ValueError(f"Unknown balance: {balance}")
    known_ids = {f["id"] for f in plan["fixes"]}
    unknown = [i for i in fix_ids if i not in known_ids]
    if unknown:
        raise ValueError(f"Unknown fix ids: {unknown}")
    selected = set(fix_ids)
    target = plan["target_column"]
    task = plan.get("task", "classification")
    work = df.copy()
    applied: list[dict] = []

    def _drop_cols(fix_id: str, cols: list[str], title: str):
        present = [c for c in cols if c in work.columns]
        if present:
            work.drop(columns=present, inplace=True)
            applied.append({"id": fix_id, "title": title, "columns": [str(c) for c in present]})

    if "drop_index_columns" in selected:
        cols = next((f["columns"] for f in plan["fixes"] if f["id"] == "drop_index_columns"), [])
        _drop_cols("drop_index_columns", cols, "Dropped index columns")
    for f in plan["fixes"]:
        if f["id"].startswith("drop_leakage:") and f["id"] in selected:
            _drop_cols(f["id"], f["columns"], f"Dropped leakage column {f['columns'][0] if f['columns'] else ''}")
    if "convert_numeric" in selected:
        cols = next((f["columns"] for f in plan["fixes"] if f["id"] == "convert_numeric"), [])
        present = [c for c in cols if c in work.columns]
        if present:
            work, info = convert_numeric_like_columns(work)
            applied.append({"id": "convert_numeric", "title": "Converted text columns to numbers",
                            "columns": [str(c) for c in present]})
    if "drop_high_cardinality" in selected:
        cols = next((f["columns"] for f in plan["fixes"] if f["id"] == "drop_high_cardinality"), [])
        _drop_cols("drop_high_cardinality", cols, "Dropped high-cardinality columns")
    if "drop_duplicates" in selected:
        index_cols = index_like_columns(work)
        hc = high_cardinality_columns(work.drop(columns=[target]) if target in work.columns else work,
                                      DEFAULT_MAX_ONEHOT_CATEGORIES)
        guard_names = {e["column"] for e in hc}
        subset = [c for c in work.columns if c not in set(index_cols) and c not in guard_names]
        before = len(work)
        if subset:
            work = work.drop_duplicates(subset=subset)
        dropped = before - len(work)
        if dropped:
            applied.append({"id": "drop_duplicates", "title": f"Dropped {dropped} duplicate row(s)", "columns": []})
    if balance != "none":
        if task != "classification":
            applied.append({"id": "balance", "title": "Balance skipped: regression task has no classes", "columns": []})
        elif target not in work.columns:
            applied.append({"id": "balance", "title": "Balance skipped: target column was dropped", "columns": []})
        else:
            X = work.drop(columns=[target])
            y = work[target]
            X_bal, y_bal, info = _balance_train(X, y, balance, random_state)
            work = X_bal.copy()
            work[target] = y_bal.values
            applied.append({"id": "balance",
                            "title": f"Balanced train data ({balance}): {info['counts_before']} -> {info['counts_after']}",
                            "columns": []})
    summary = {
        "rows_before": int(plan["rows_before"]),
        "columns_before": int(plan["columns_before"]),
        "rows_after": int(len(work)),
        "columns_after": int(len(work.columns)),
        "applied": applied,
        "balance": balance,
    }
    return work, summary
