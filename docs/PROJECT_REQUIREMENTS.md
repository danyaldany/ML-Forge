# MLForge AI — Project Requirements

## Purpose
MLForge AI is a complete AI/ML Engineering Automation Platform: dataset upload →
EDA → preprocessing → AutoML training → evaluation → explainability →
LangGraph multi-agent assistant → experiment tracking / model registry →
deployment package generation. Built in 12 phases, one phase at a time,
each verified before the next started.

## Users
- **Dani** (owner / data scientist): uploads datasets, runs the full pipeline,
  chats with the AI assistant, downloads deployment packages.

## Functional requirements (all implemented, Phases 1–12)
| # | Requirement | Phase | Status |
|---|-------------|-------|--------|
| 1 | Dashboard with 10 sections, dark-first, real counts only | 2 | ✅ |
| 2 | Dataset upload (CSV/Excel/JSON, max 100 MB) + profiling | 4 | ✅ |
| 3 | EDA: numeric summary, categorical distribution, correlation, outliers | 4 | ✅ |
| 4 | Leakage-free preprocessing (split first, fit on train only) | 5 | ✅ |
| 5 | AutoML training zoo (7 classification, 7 regression models) | 6 | ✅ |
| 6 | Evaluation: confusion matrix, classification report, ROC-AUC, MAE/MSE/RMSE/R², overfitting indicator | 7 | ✅ |
| 7 | Explainability: permutation importance, native importance, SHAP if installed, individual prediction explanations | 7 | ✅ |
| 8 | LangGraph multi-agent assistant (7 agents), Gemini primary, human approval before training | 8 | ✅ |
| 9 | MLflow experiment tracking + model registry with versions/stages/download | 9 | ✅ |
| 10 | Deployment package: standalone FastAPI prediction API + Dockerfile + README | 10 | ✅ |
| 11 | Integration tests, Playwright E2E, production docs | 11–12 | ✅ |

## Non-functional requirements
- **Honesty (hard rule):** never fabricate metrics/charts/results. Every number
  comes from real computation (pandas / scikit-learn). Best model is "best by
  this metric only", never universally best. If a method is unavailable
  (SHAP, XGBoost), say so clearly.
- **CPU-only, 8 GB RAM, max 1 concurrent training job.** Lightweight deps.
- **LLM keys optional:** core ML works with no key. Gemini is primary
  (`gemini-2.0-flash`); OpenAI/Ollama are optional fallbacks.
- **Safety:** never execute arbitrary LLM-generated Python in the FastAPI
  process; never deploy externally without explicit approval; secrets only
  in `.env`, never hardcoded or shown in UI.
- **Quality gate (Dani's rule):** every phase is tested by astro (backend
  pytest, live server checks, frontend typecheck/build/lint/tests) before
  moving on, and Dani checks each phase himself before approving the next.

## Environment
- Python 3.12, Node 24, npm 10. SQLite by default (Postgres via `DATABASE_URL`).
- Key versions (Nov 2026): Next.js 15.1.8 (upgraded from 15.1.7 to fix
  CVE-2025-66478), FastAPI, scikit-learn 1.6.0, pandas 2.2.3, MLflow 2.18.0,
  LangGraph 0.2.62, Playwright 1.49.1, Vitest 2.1.8.
