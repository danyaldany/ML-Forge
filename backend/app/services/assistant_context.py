"""Setup features (Nov 2026) — Gemini AI Workspace data summary.

Builds the REAL-data summary the assistant explains: profile numbers
(rows/columns/missing/duplicates), target distribution, top correlations,
leakage warnings (from the Dataset Guard), and the latest experiment's
stored metrics — then a deterministic next step derived from those
numbers. Nothing here is invented; Gemini (when a key is set) only
narrates this summary, it never supplies numbers of its own.
"""
from __future__ import annotations

import json

from sqlalchemy.orm import Session

from app.agents.tools import analyze_dataset
from app.core.llm import gemini_available, gemini_generate
from app.database.models import Dataset, Experiment, TrainingRun
from app.ml_engine.data_analysis.fix_plan import analyze_fixes
from app.ml_engine.data_analysis.profiler import load_dataframe

IMBALANCE_MINORITY_SHARE = 0.30
LOW_METRIC = 0.60


def _latest_experiment(db: Session, dataset: Dataset) -> dict | None:
    exp = (db.query(Experiment).filter(Experiment.dataset_id == dataset.id)
           .order_by(Experiment.created_at.desc()).first())
    if not exp:
        exp = (db.query(Experiment).filter(Experiment.project_id == dataset.project_id)
               .order_by(Experiment.created_at.desc()).first())
    if not exp:
        return None
    models = []
    for run in db.query(TrainingRun).filter(TrainingRun.experiment_id == exp.id).all():
        try:
            metrics = json.loads(run.metrics_json or "{}")
        except json.JSONDecodeError:
            metrics = {}
        models.append({"model": run.model_name, "test_metrics": metrics})
    if not models:
        return None
    key = "f1" if any("f1" in m["test_metrics"] for m in models) else "r2"
    best = max(models, key=lambda m: m["test_metrics"].get(key, -1e18))
    return {"experiment_id": exp.id, "target_column": exp.target_column, "task": exp.task,
            "metric_key": key, "best_model": best["model"],
            "best_value": best["test_metrics"].get(key), "models": models}


def _next_step(summary: dict) -> str:
    if summary["leakage_warnings"]:
        cols = ", ".join(summary["leakage_warnings"])
        return (f"Drop {cols} first — it almost perfectly predicts the target, so any model trained "
                "with it will show a fake perfect score. Use Datasets → Fix dataset and uncheck nothing: "
                "leakage columns are already selected for dropping.")
    if not summary["target_column"]:
        return "Pick a target column (e.g. Churn) — then I can check class balance and suggest training settings."
    imb = summary.get("imbalance")
    if imb:
        return (f"Classes are imbalanced ({imb['detail']}) — train with balance SMOTE in AutoML Lab "
                "(it balances only the train split) and compare against the plain run.")
    if summary["missing_total"] > 0:
        top = summary["top_missing_columns"][0] if summary["top_missing_columns"] else None
        where = f" — most in {top['column']} ({top['missing']} values)" if top else ""
        return (f"{summary['missing_total']} missing values{where} — run Preprocess in EDA Studio "
                "(missing values are imputed, duplicates dropped), then train.")
    if not summary["latest_experiment"]:
        return "No models trained yet — train in AutoML Lab (Logistic Regression + Random Forest + XGBoost), then ask me to evaluate."
    exp = summary["latest_experiment"]
    best = exp["best_value"]
    if best is not None and best < LOW_METRIC:
        return (f"Best test {exp['metric_key']} is only {best:.3f} ({exp['best_model']}) — try XGBoost, "
                "check the top SHAP features on the Experiments page, and look for leakage or a better target.")
    return (f"Best model is {exp['best_model']} (test {exp['metric_key']} "
            f"{best:.3f}) — it is ready to deploy from the Deployment page, or run batch prediction from Model Registry.")


def build_dataset_summary(db: Session, dataset_id: str, target_column: str | None = None,
                          task: str = "classification") -> dict:
    """Real-data summary for one dataset. Returns {"error": ...} when the
    dataset has no file/profile."""
    d = db.get(Dataset, dataset_id)
    if not d or not d.file_path:
        return {"error": "Dataset not found or has no file yet. Upload a CSV first."}
    result, _log = analyze_dataset(db, dataset_id)
    if "error" in result:
        return {"error": result["error"]}
    profile = result["profile"]
    df = load_dataframe(d.file_path)

    target_dist = None
    imbalance = None
    if target_column and target_column in df.columns:
        counts = {str(k): int(v) for k, v in df[target_column].value_counts(dropna=True).items()}
        target_dist = {"column": target_column, "counts": counts, "total": int(sum(counts.values()))}
        if len(counts) == 2:
            minority = min(counts.values())
            share = minority / max(1, sum(counts.values()))
            if share < IMBALANCE_MINORITY_SHARE:
                imbalance = {"minority_share": round(share, 3),
                             "detail": ", ".join(f"{k}: {v}" for k, v in counts.items())}

    leakage_warnings: list[str] = []
    if target_column and target_column in df.columns:
        try:
            plan = analyze_fixes(df, target_column, task)
            leakage_warnings = [f["columns"][0] for f in plan["fixes"] if f.get("warning") and f.get("columns")]
        except ValueError:
            leakage_warnings = []

    pairs = []
    for a, row in (profile.get("correlation") or {}).items():
        for b, v in (row or {}).items():
            if a < b and v is not None:
                pairs.append({"a": a, "b": b, "r": round(float(v), 3)})
    pairs.sort(key=lambda p: -abs(p["r"]))
    top_corr = pairs[:5]

    missing_total = int(sum(profile.get("missing", {}).values()))
    top_missing = sorted(
        ({"column": c["name"], "missing": int(c["missing"]), "missing_pct": c["missing_pct"]}
         for c in profile.get("columns", []) if c.get("missing", 0) > 0),
        key=lambda c: -c["missing"])[:3]

    summary = {
        "dataset": d.name,
        "dataset_id": d.id,
        "rows": int(profile["shape"]["rows"]),
        "columns": int(profile["shape"]["columns"]),
        "missing_total": missing_total,
        "duplicate_rows": int(profile.get("duplicate_rows", 0)),
        "top_missing_columns": top_missing,
        "target_column": target_column,
        "target_distribution": target_dist,
        "imbalance": imbalance,
        "leakage_warnings": leakage_warnings,
        "top_correlations": top_corr,
        "quality_checks": profile.get("quality_checks", []),
        "latest_experiment": _latest_experiment(db, d),
        "gemini_configured": gemini_available(),
    }
    summary["next_step"] = _next_step(summary)
    lines = [f"{summary['dataset']}: {summary['rows']:,} rows, {summary['columns']} columns, "
             f"{missing_total} missing values, {summary['duplicate_rows']} duplicate rows."]
    if target_dist:
        lines.append(f"Target {target_column}: " + ", ".join(f"{k} {v}" for k, v in target_dist["counts"].items()) + ".")
    if leakage_warnings:
        lines.append("Leakage warning: " + ", ".join(leakage_warnings) + " almost perfectly predict the target.")
    if top_corr:
        lines.append("Strongest correlations: " + "; ".join(f"{p['a']} / {p['b']} (r={p['r']})" for p in top_corr) + ".")
    exp = summary["latest_experiment"]
    if exp:
        lines.append(f"Latest training: best {exp['best_model']} (test {exp['metric_key']} {exp['best_value']:.3f}).")
    else:
        lines.append("No models trained yet.")
    lines.append("Next step: " + summary["next_step"])
    summary["summary_text"] = " ".join(lines)
    return summary


def explain_with_gemini(summary: dict) -> tuple[str | None, str | None]:
    """Narrate the real-data summary with Gemini. Returns (text, error).
    The prompt carries ONLY the computed summary — Gemini is told to use
    no other numbers. Without a key, returns (None, reason) and the
    caller shows the summary + next step instead (never a fake answer)."""
    if not gemini_available():
        return None, ("Gemini API key is not set. Set it in Settings (backend .env) to get AI explanations. "
                      "The data summary below is computed from your real dataset — no key needed for that.")
    prompt = ("You are MLForge AI, an ML engineering assistant. Explain this dataset summary to the user "
              "in a short Roman Urdu / English mix. Use ONLY the numbers given here — never invent metrics. "
              "End with the recommended next step, in your own words.\n\n"
              f"Summary (real computed data):\n{json.dumps(summary, indent=2)}")
    return gemini_generate(prompt)
