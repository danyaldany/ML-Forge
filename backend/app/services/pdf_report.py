"""Setup features (Nov 2026) — PDF report generation (fpdf2, pure Python).

Builds a real EDA + evaluation report from REAL computed data only:
the pandas profile (rows/columns, missing values, dtypes, distributions,
correlations) and the stored test metrics of the latest experiment for
the dataset (no re-training, no invented numbers). Core fonts only
(Helvetica, latin-1), so every string is sanitised before writing.
"""
from __future__ import annotations

from datetime import datetime, timezone

from fpdf import FPDF

MAX_CAT_COLUMNS = 8
MAX_CAT_VALUES = 5
MAX_CORR_PAIRS = 8


def _safe(value) -> str:
    """Make a value safe for fpdf2's latin-1 core fonts."""
    text = "" if value is None else str(value)
    return (text.replace("→", "->").replace("·", "-").replace("—", "-")
            .replace("–", "-").replace("≥", ">=").replace("≤", "<=")
            .encode("latin-1", "replace").decode("latin-1"))


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return _safe(value)


class _ReportPDF(FPDF):
    def __init__(self, dataset_name: str):
        super().__init__()
        self.dataset_name = _safe(dataset_name)
        self.set_auto_page_break(auto=True, margin=15)

    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.cell(0, 8, "MLForge AI - EDA & Evaluation Report", align="L")
        self.set_font("Helvetica", "", 9)
        self.cell(0, 8, _safe(self.dataset_name), align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(180, 180, 180)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"MLForge AI v{self.version}  |  Page {self.page_no()}/{{nb}}", align="C")

    version = "1.1.0"

    def section(self, title: str):
        self.set_font("Helvetica", "B", 13)
        self.cell(0, 10, _safe(title), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body(self, text: str):
        self.set_font("Helvetica", "", 10)
        # multi_cell leaves the cursor at the end of the last line (right
        # margin) — reset to the left margin or the NEXT multi_cell has
        # zero width and raises "Not enough horizontal space".
        self.multi_cell(0, 6, _safe(text), new_x="LMARGIN", new_y="NEXT")

    def bullet(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 6, "- " + _safe(text), new_x="LMARGIN", new_y="NEXT")

    def kv(self, label: str, value: str):
        self.set_font("Helvetica", "B", 10)
        self.cell(45, 6, _safe(label))
        self.set_font("Helvetica", "", 10)
        self.cell(0, 6, _safe(value), new_x="LMARGIN", new_y="NEXT")


def _top_correlations(correlation: dict) -> list[tuple[str, str, float]]:
    pairs: list[tuple[str, str, float]] = []
    for a, row in (correlation or {}).items():
        for b, v in (row or {}).items():
            if a < b and v is not None:
                pairs.append((a, b, float(v)))
    pairs.sort(key=lambda p: -abs(p[2]))
    return pairs[:MAX_CORR_PAIRS]


def build_report_pdf(dataset_name: str, profile: dict, evaluations: list[dict] | None = None,
                     version: str = "1.1.0") -> bytes:
    """evaluations: [{model, test_metrics}] from the stored TrainingRuns.
    Returns the PDF as bytes."""
    pdf = _ReportPDF(dataset_name)
    pdf.version = version
    pdf.alias_nb_pages()
    pdf.add_page()

    shape = profile.get("shape", {})
    rows, cols = int(shape.get("rows", 0)), int(shape.get("columns", 0))
    columns = profile.get("columns", [])
    missing_total = sum(int(c.get("missing", 0)) for c in columns)

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, _safe(dataset_name), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  |  MLForge AI v{version}",
            new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # 1) Dataset profile
    pdf.section("1. Dataset profile")
    pdf.kv("Rows:", f"{rows:,}")
    pdf.kv("Columns:", str(cols))
    pdf.kv("Missing values (total):", f"{missing_total:,}")
    pdf.kv("Duplicate rows:", str(profile.get("duplicate_rows", 0)))
    pdf.ln(2)
    for q in profile.get("quality_checks", []):
        pdf.bullet(q)
    pdf.ln(3)

    # 2) Columns table
    pdf.section("2. Columns")
    with pdf.table(col_widths=(38, 22, 20, 20, 20)) as table:
        hdr = table.row()
        for h in ("Column", "Type", "Missing", "Missing %", "Unique"):
            hdr.cell(h)
        for c in columns:
            row = table.row()
            row.cell(_safe(c.get("name")))
            row.cell(_safe(c.get("dtype")))
            row.cell(str(c.get("missing", 0)))
            row.cell(_fmt(c.get("missing_pct")))
            row.cell(str(c.get("unique", 0)))
    pdf.ln(3)

    # 3) Numeric summary
    numeric = profile.get("numeric_summary", {})
    if numeric:
        pdf.section("3. Numeric summary")
        with pdf.table(col_widths=(34, 20, 20, 20, 20, 20, 20)) as table:
            hdr = table.row()
            for h in ("Column", "Mean", "Median", "Std", "Min", "Max", "Outliers"):
                hdr.cell(h)
            for col, s in numeric.items():
                row = table.row()
                row.cell(_safe(col))
                for k in ("mean", "median", "std", "min", "max"):
                    row.cell(_fmt(s.get(k)))
                row.cell(str(profile.get("outliers_iqr", {}).get(col, 0)))
        pdf.ln(3)

    # 4) Categorical distributions (top values)
    cat_dist = profile.get("categorical_distribution", {})
    if cat_dist:
        pdf.section("4. Categorical distribution (top values)")
        for col, dist in list(cat_dist.items())[:MAX_CAT_COLUMNS]:
            top = list(dist.items())[:MAX_CAT_VALUES]
            pdf.body(f"{col}: " + ", ".join(f"{k} ({v})" for k, v in top))
        pdf.ln(3)

    # 5) Top correlations
    pairs = _top_correlations(profile.get("correlation", {}))
    if pairs:
        pdf.section("5. Top correlations (|r|, numeric columns)")
        with pdf.table(col_widths=(55, 55, 25)) as table:
            hdr = table.row()
            for h in ("Column A", "Column B", "r"):
                hdr.cell(h)
            for a, b, r in pairs:
                row = table.row()
                row.cell(_safe(a))
                row.cell(_safe(b))
                row.cell(f"{r:.3f}")
        pdf.ln(3)

    # 6) Evaluation (stored metrics only — never re-trained here)
    pdf.section("6. Evaluation (latest experiment, stored test metrics)")
    if not evaluations:
        pdf.body("No trained experiment for this dataset yet — train models in AutoML Lab first.")
    else:
        metric_key = "f1" if any("f1" in (e.get("test_metrics") or {}) for e in evaluations) else "r2"
        best = max(evaluations, key=lambda e: (e.get("test_metrics") or {}).get(metric_key, -1e18))
        pdf.body(f"Best model by test {metric_key}: {best['model']} "
                 f"({metric_key} {(best.get('test_metrics') or {}).get(metric_key, 0):.3f})")
        pdf.ln(2)
        with pdf.table(col_widths=(45, 25, 25, 25, 25)) as table:
            hdr = table.row()
            for h in ("Model", "Accuracy", "F1 / R2", "ROC-AUC", "Train acc"):
                hdr.cell(h)
            for e in evaluations:
                m = e.get("test_metrics") or {}
                row = table.row()
                row.cell(_safe(e.get("model")))
                row.cell(_fmt(m.get("accuracy")))
                row.cell(_fmt(m.get(metric_key)))
                row.cell(_fmt(m.get("roc_auc")))
                row.cell(_fmt(m.get("train_accuracy")))
        pdf.ln(3)
        best_m = best.get("test_metrics") or {}
        cm = best_m.get("confusion_matrix")
        if cm and cm.get("matrix"):
            labels = [str(x) for x in cm.get("labels", [])]
            pdf.body(f"Confusion matrix — {best['model']} (rows = actual, columns = predicted; "
                     f"{cm.get('total', 0)} test rows):")
            with pdf.table(col_widths=(30, *[25 for _ in labels])) as table:
                hdr = table.row()
                hdr.cell("Actual \\ Pred")
                for lab in labels:
                    hdr.cell(lab)
                for i, lab in enumerate(labels):
                    row = table.row()
                    row.cell(lab)
                    for v in cm["matrix"][i]:
                        row.cell(str(v))
            pdf.ln(2)
        report = best_m.get("classification_report") or {}
        classes = {k: v for k, v in report.items() if isinstance(v, dict) and "precision" in v}
        if classes:
            pdf.body(f"Per-class metrics — {best['model']}:")
            with pdf.table(col_widths=(30, 25, 25, 25, 25)) as table:
                hdr = table.row()
                for h in ("Class", "Precision", "Recall", "F1", "Support"):
                    hdr.cell(h)
                for cls, vals in classes.items():
                    row = table.row()
                    row.cell(_safe(cls))
                    row.cell(_fmt(vals.get("precision")))
                    row.cell(_fmt(vals.get("recall")))
                    row.cell(_fmt(vals.get("f1-score")))
                    row.cell(str(vals.get("support", "-")))
    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 5, _safe("Generated by MLForge AI from real computed data — profile numbers come from the "
                         "pandas profiler and metrics from stored training runs. No fabricated values."),
                   new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
