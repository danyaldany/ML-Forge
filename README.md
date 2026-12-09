# MLForge AI — AI/ML Engineering Automation Platform

> Status: **ALL 12 PHASES COMPLETE — MLForge AI is done.** Backend 25/25 pytest passed, frontend typecheck + build + lint + Vitest passed, Playwright E2E 2/2 passed, live end-to-end flow verified.
> See `docs/` for requirements, API docs, agent architecture, installation, testing and database schema.
>
> **Fixes — 14 Nov 2026 (3 gaps found after completion, all fixed + re-verified):** (1) Next.js **15.1.8 → 15.1.11** — 15.1.9 fixed the React2Shell RCE (CVE-2025-66478, CVSS 10.0) but npm/Vercel flag it vulnerable to the Dec 11 follow-ups (CVE-2025-55183/55184/67779); 15.1.11 is the vendor-named patched version for the 15.1.x line. (2) `docker/Dockerfile.backend` + `docker/Dockerfile.frontend` created to match `docker-compose.yml` (Python 3.12/uvicorn :8000, Node 24/Next :3000). Docker is NOT installed in this sandbox, so **Docker builds are unverified here** — run `docker compose --profile full up --build` on a machine with Docker. (3) Reports page wired to the real `GET /api/v1/datasets/{id}/eda-report` endpoint (dataset picker + view/download real Markdown report, verified in browser).

MLForge AI is an intelligent AI/ML Engineering Workspace that automates repetitive ML engineering tasks: upload datasets, analyze data, preprocess, train multiple models, compare experiments, evaluate, explain predictions, and prepare models for deployment.

**Rule of this project:** No fabricated results. Every metric, chart and experiment output must come from real computation (pandas / scikit-learn / XGBoost).

## Phases (step-by-step, ek waqt mein ek phase)

| Phase | Scope | Status |
|---|---|---|
| 1 | Project foundation & architecture | ✅ Done |
| 2 | Frontend dashboard & navigation | ✅ Done |
| 3 | Backend APIs & database | ✅ Done — 3/3 tests passed |
| 4 | Dataset upload & intelligence / EDA | ✅ Done — 5/5 tests passed |
| 5 | Preprocessing engine | ✅ Done — 7/7 tests passed |
| 6 | AutoML training engine | ✅ Done — 11/11 tests passed |
| 7 | Evaluation & explainability | ✅ Done — 14/14 tests passed |
| 8 | LangGraph multi-agent integration | ✅ Done — 18/18 tests passed |
| 9 | Experiment tracking & model registry | ✅ Done — 21/21 tests passed |
| 10 | Deployment automation | ✅ Done — 24/24 tests passed |
| 11–12 | Integration, testing, production docs | ✅ Done — 25/25 tests passed |
| 4 | Dataset upload & intelligence / EDA | ⏳ |
| 5 | Preprocessing engine | ⏳ |
| 6 | AutoML training engine | ⏳ |
| 7 | Evaluation & explainability | ⏳ |
| 8 | LangGraph multi-agent integration | ⏳ |
| 9 | Experiment tracking & model registry | ⏳ |
| 10 | Deployment automation | ⏳ |
| 11 | Complete integration & testing | ⏳ |
| 12 | Production preparation & documentation | ⏳ |

## Tech Stack (decided in Phase 1)

- **Frontend:** Next.js (App Router) + React + TypeScript (strict) + Tailwind CSS + shadcn/ui + Framer Motion + Plotly.js + TanStack Query
- **Backend:** Python 3.12 + FastAPI + Pydantic + SQLAlchemy + Alembic
- **ML:** Pandas, NumPy, scikit-learn, XGBoost (optional), SciPy, SHAP, Joblib
- **Agents:** LangGraph + LangChain (where useful), OpenAI / Gemini / Ollama (configurable, optional)
- **DB / Storage:** PostgreSQL + Redis + local artifact storage (ChromaDB only if semantic retrieval is needed)
- **Jobs / Tracking:** Celery + Redis, MLflow
- **Deploy / Test:** Docker + Docker Compose, Pytest, Vitest, Playwright

## Hardware constraints (from master prompt)

Windows 11, 8 GB RAM, CPU-only, limited disk. So:
- Lightweight dependencies, CPU-compatible algorithms only, no GPU required
- Heavy services (Postgres/Redis/MLflow/Celery) are optional via Docker profiles
- Limit concurrent training jobs, no large local LLM required — cloud LLM APIs are configurable

## Project structure

```
mlforge-ai/
  frontend/  app/ components/ hooks/ lib/ types/
  backend/   app/{api,agents,orchestrator,ml_engine/{data_analysis,preprocessing,training,evaluation,explainability},services,database,schemas,workers,core}  tests/
  artifacts/ storage/{datasets,models,reports}/ docs/ docker/ scripts/ data/samples/
  docker-compose.yml  .env.example  README.md
```

See `docs/SYSTEM_ARCHITECTURE.md` and `docs/DEVELOPMENT_ROADMAP.md` for details.

## Quick start (Phase 1 only)

Phase 1 is foundation only — no server runs yet. That is intentional (phases mein ban raha hai).

```bash
cp .env.example .env
# edit .env — LLM keys optional, core ML works without them
```

Phase 2 onwards will add runnable frontend/backend. Full run instructions will be in `docs/INSTALLATION_GUIDE.md` (Phase 12).

## Environment variables

See `.env.example`. Secrets are never committed. LLM keys are optional.
