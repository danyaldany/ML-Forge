# MLForge AI — AI/ML Engineering Automation Platform

![Version](https://img.shields.io/badge/version-1.1.0-blue)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Next.js](https://img.shields.io/badge/Next.js-15.1.11-black)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Tests](https://img.shields.io/badge/backend_tests-123_passed-brightgreen)

**From raw dataset to deployed model — in one place, with real numbers only.**

MLForge AI is a complete AI/ML engineering workspace. Upload a dataset, explore it, clean it, train models, explain predictions and deploy — without writing boilerplate code. Every metric, chart and report comes from real computation (pandas / scikit-learn / XGBoost). Nothing is fabricated.

> **Verified:** backend **123 pytest passed** · frontend typecheck + build **13/13 pages** · ESLint clean · Vitest 3 passed · Playwright **17 passed** · live end-to-end flow verified on a real Telco churn dataset (7,043 rows).

## Table of contents

- [Features](#features)
- [Tech stack](#tech-stack)
- [Installation](#installation)
  - [Option A — Docker (recommended)](#option-a--docker-recommended)
  - [Option B — Local run](#option-b--local-run)
- [Configuration](#configuration)
- [How to use](#how-to-use)
- [API reference](#api-reference)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [What's new in v1.1.0](#whats-new-in-v110)
- [Hardware requirements](#hardware-requirements)

## Features

| Area | What you get |
|---|---|
| **Dataset upload & EDA** | CSV / Excel / JSON (max 100 MB), instant profiling, missing values, distributions, correlation heatmap |
| **Dataset Guard** | Leakage scan (any single feature predicting the target ≥ 0.99), smart dedup (index-like columns ignored), TF-IDF text support, perfect-score warning |
| **One-click dataset fix** | Preview first, then apply: drop index-like / leakage / high-cardinality columns, convert numeric-like text, drop duplicates. Original dataset untouched — a cleaned copy is created |
| **Preprocessing** | Leakage-free splits (split first, fit on train only); class balancing: none / undersample / oversample / SMOTE (train-only, after split) |
| **AutoML training** | Logistic Regression, Random Forest, XGBoost; model comparison charts with overlaid ROC / PR curves |
| **Evaluation & explainability** | Confusion matrix heatmap, per-class precision / recall, SHAP values + permutation importance, per-prediction explanations |
| **Batch prediction** | Upload a CSV, get predictions back (cap 10,000 rows) |
| **Deployment packages** | One-click standalone FastAPI app + Streamlit test app from any trained model |
| **AI Workspace** | LangGraph multi-agent assistant (7 agents, human approval before training), Gemini as primary LLM — explains your real data and suggests the next step |
| **PDF reports** | EDA + evaluation report as a downloadable PDF |
| **Tracking & registry** | MLflow experiment tracking, run history compare, model registry with delete |

## Tech stack

- **Frontend:** Next.js 15.1.11 (App Router) + React + TypeScript (strict) + Tailwind CSS + lucide-react + Framer Motion
- **Backend:** Python 3.12 + FastAPI + Pydantic + SQLAlchemy
- **ML:** pandas, NumPy, scikit-learn, XGBoost 3.0.2, SHAP 0.46.0, imbalanced-learn 0.13.0
- **Agents:** LangGraph, Gemini (`gemini-2.0-flash`) — key optional, core ML works without it
- **Database:** SQLite by default (PostgreSQL + Redis + MLflow optional via Docker `--profile full`)
- **Tests:** Pytest, Vitest, Playwright

## Installation

### Prerequisites

- **Git**
- **Docker Desktop** (only for Option A)
- **Python 3.12** and **Node.js 18+** (only for Option B)
- 8 GB RAM, CPU-only — no GPU needed

### Option A — Docker (recommended)

One command runs everything (frontend + backend + SQLite database):

```bash
git clone https://github.com/danyaldany/ML-Forge.git
cd ML-Forge
cp .env.example .env
# edit .env — GEMINI_API_KEY is optional, core ML works without it
docker compose up --build
```

Then open:

- **App:** http://localhost:3000
- **Backend API:** http://localhost:8000 — interactive docs at `/docs`, health check at `/health`

Your data is saved in the `./storage` folder, so it survives restarts.

> Note: the first `docker compose up --build` on your machine is the true test for the Docker setup. See `docker/README.md` for details.

### Option B — Local run

**1. Backend**

```bash
cd backend
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

> Note: XGBoost pulls a ~336 MB Nvidia wheel as a dependency on Linux — `pip install` downloads a lot and needs disk space.

**2. Frontend** (open a new terminal)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000. The frontend talks to the backend at `http://localhost:8000` — start the backend first, otherwise pages show empty lists.

## Configuration

Copy `.env.example` to `.env` and fill in what you need. **Never commit `.env`** — it is git-ignored. Secrets only live in `.env`, never in code.

| Variable | Required | What it does |
|---|---|---|
| `GEMINI_API_KEY` | No | Enables the AI Workspace's Gemini explanations. Free key: [Google AI Studio](https://aistudio.google.com/app/apikey). Without it, the assistant still shows real computed summaries — it just won't narrate them with AI |
| `DATABASE_URL` | No | Default: SQLite `./storage/mlforge.db`. Set a Postgres URL only if you want Postgres |
| `STORAGE_PATH` | No | Where datasets / models / reports are saved (default `./storage`) |

You can also set the Gemini key from inside the app: **Settings → LLM Provider → paste key → Save key**. It is saved to `backend/.env` (mode 0600), never shown back, and takes effect immediately — no restart needed.

## How to use

The sidebar follows the ML workflow, step by step:

**1. Upload a dataset — Datasets**
Click **Upload**, pick a CSV / Excel / JSON file (max 100 MB). Any tabular data works — for example the Telco Customer Churn dataset from Kaggle (7,043 rows, 21 columns).

**2. Explore it — EDA Studio**
Profile table (column, type, missing %, unique values), categorical distributions as bar charts, correlation heatmap. High-cardinality columns (like IDs) are flagged — they are not useful features.

**3. Fix it (optional) — Datasets → Fix dataset**
Click **Analyse fixes** — you get a preview, one line per fix with the reason (drop ID column, convert a numeric-like column, drop duplicates, leakage warning). Tick what you want, click **Apply selected fixes**. A new cleaned dataset is created; your original stays untouched.

**4. Preprocess — EDA Studio / AutoML Lab**
Pick the **target column** (the thing you want to predict — e.g. `Churn`, never an ID column like `customerID`). Choose a balancing option if classes are imbalanced: **SMOTE** is best for numeric data, **oversample** for text-heavy data. Balancing is applied to train data only, after the split — no leakage.

**5. Train — AutoML Lab**
Select models (Logistic Regression, Random Forest, XGBoost) and click **Train**. You get a comparison card: metric bars + overlaid ROC curves for every model.

**6. Evaluate — Experiments**
ROC / PR curves, confusion matrix heatmap, per-class precision / recall bars. Compare past runs: tick 2–5 experiments → **Compare**.

**7. Explain — Experiments → Explainability**
SHAP mean |SHAP| bars show which features drive predictions, and **Explain one prediction** shows why a single row got its prediction (green = pushed up, red = pushed down).

**8. Predict on new data — Model Registry → Batch predict**
Upload a CSV of new rows (no target column needed) and download a predictions CSV with `prediction` + `probability_<class>` columns.

**9. Deploy — Deployment**
Generate a standalone deployment package (FastAPI app + Streamlit test app) from any trained model and download it as a zip.

**10. Report — Reports**
Download the EDA + evaluation report as PDF or Markdown.

**AI Workspace (any time)** — ask the assistant to explain your dataset. With a Gemini key set, it narrates the real numbers and suggests the next step (e.g. "classes are imbalanced — try SMOTE"). Without a key it still shows the computed summary and never pretends.

### Example result (real data)

Telco churn dataset, 7,043 rows → 7,021 after cleaning, 45 features:

| Model | F1 | Accuracy | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.795 | 0.803 | 0.840 |
| Random Forest | 0.770 | 0.781 | 0.811 |
| XGBoost (+ SMOTE) | 0.777 | — | 0.818 |

Top drivers (SHAP): tenure, TotalCharges, MonthlyCharges.

## API reference

Base URL: `http://localhost:8000`. Full interactive docs at `/docs`.

| Method & path | What it does |
|---|---|
| `GET /health` | Health + version (`1.1.0`) |
| `POST /api/v1/datasets` | Upload a dataset (multipart file) |
| `GET /api/v1/datasets/{id}/eda-report` | EDA report (Markdown) |
| `GET /api/v1/datasets/{id}/report.pdf` | EDA + evaluation report (PDF) |
| `POST /api/v1/datasets/{id}/fix/preview` | Preview one-click fixes |
| `POST /api/v1/datasets/{id}/fix/apply` | Apply selected fixes (new cleaned dataset) |
| `POST /api/v1/automl/train` | Train models on a dataset |
| `GET /api/v1/experiments` | Experiment history with stored metrics |
| `POST /api/v1/registry/models/{id}/predict-batch` | Batch prediction (CSV in, CSV out) |
| `GET /api/v1/settings/llm-status` | Gemini key status (never returns the key) |
| `GET /assistant/summary` | Real computed dataset summary + next step |

## Testing

```bash
# Backend (from backend/, unique DB per run)
DATABASE_URL="sqlite:///./test-local.db" .venv/bin/python -m pytest -q

# Frontend
cd frontend
npx tsc --noEmit        # typecheck
npm run build           # production build, 13/13 pages
npm run lint            # ESLint
npm test                # Vitest

# E2E (needs backend + frontend running)
npx playwright test
```

## Project structure

```
ML-Forge/
  frontend/   app/ components/ hooks/ lib/ types/
  backend/    app/{api,agents,orchestrator,ml_engine/{data_analysis,preprocessing,training,evaluation,explainability},services,database,schemas,core}  tests/
  artifacts/  docs/  docker/  scripts/  data/samples/
  docker-compose.yml  .env.example  README.md
```

See `docs/SYSTEM_ARCHITECTURE.md` and `docs/DEVELOPMENT_ROADMAP.md` for details.

## Troubleshooting

| Problem | Fix |
|---|---|
| Pages show empty lists / connection errors | Start the backend first: `uvicorn app.main:app --port 8000` — the frontend needs it on port 8000 |
| `sqlite3.OperationalError: unable to open database file` | Update to this version — the backend now creates the `storage/` folder on startup |
| Frontend shows old data after a code change | Rebuild: `npm run build` — `NEXT_PUBLIC_API_URL` is baked in at build time, so set it before building if your backend is not on `localhost:8000` |
| `pip install` is very slow / huge | Normal — XGBoost pulls a ~336 MB Nvidia wheel. Wait for it, and make sure you have disk space |
| Port 8000 or 3000 already in use | Stop the old server, or run on another port: `uvicorn app.main:app --port 8001` |
| AI Workspace says "key not set" | Settings → paste your Gemini API key → Save key. Free key: [Google AI Studio](https://aistudio.google.com/app/apikey) |
| Push rejected: `fetch first` | The remote has a commit you don't have (e.g. GitHub's auto README). If the remote only has that, `git push -u origin main --force` overwrites it with your code |

## What's new in v1.1.0

- **Model charts** — comparison bars, overlaid ROC / PR curves, confusion matrix heatmap, per-class bars, history compare
- **Smart features** — one-click dataset fix (preview → apply), SHAP explainability, XGBoost + SMOTE, batch prediction
- **Setup** — Docker one-command setup, Gemini key settings in the app, PDF reports, version shown in Settings + sidebar
- **Fixes** — high-cardinality guard, blank strings → NaN, numeric-like columns auto-converted, fresh-install storage bug, evaluation dataset resolution

## Hardware requirements

Windows 11, 8 GB RAM, CPU-only, limited disk. Lightweight dependencies, CPU-compatible algorithms only, no GPU required. Heavy services (Postgres / Redis / MLflow) are optional via Docker profiles. Max 1 concurrent training job.
