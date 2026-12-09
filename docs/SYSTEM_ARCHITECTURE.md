# SYSTEM_ARCHITECTURE.md — MLForge AI (Phase 1)

## 1. Analysis of the master prompt

**Kya ban raha hai:** Ek real ML engineering workspace, sirf chatbot/dashboard nahi. User CSV/Excel/JSON upload kare, EDA dekhe, preprocessing configure kare, multiple models train kare, compare kare, explainability dekhe, deployment package download kare, aur AI assistant se real backend tools ke through kaam karwaye.

**Sab se bara risk:**
1. Fake metrics — is liye har metric real sklearn computation se aayegi. Koi hardcoded accuracy nahi.
2. Scope bohot bara hai (12 phases, 10 modules, 7 agents) — is liye phases mein banega, ek phase verify kiye baghair agla nahi.
3. 8GB RAM / CPU-only — heavy services optional, ek waqt mein max 1 training job, XGBoost/SHAP optional.
4. LLM-generated code ko FastAPI process mein kabhi execute nahi karna — isolated worker, timeout + CPU/memory limits (Phase 8 mein implement hoga).

## 2. Architecture (decided)

```
Browser (Next.js)
   │ REST / TanStack Query
   ▼
FastAPI (backend/app)
   ├─ api/          — REST endpoints, Pydantic validation, auth, rate-limit
   ├─ core/         — config (.env), logging, security, errors
   ├─ database/     — SQLAlchemy models + Alembic migrations
   ├─ ml_engine/    — pure ML: data_analysis, preprocessing, training,
   │                  evaluation, explainability (no HTTP logic here)
   ├─ services/     — projects/datasets/experiments/registry/deployment
   ├─ agents/ + orchestrator/ — LangGraph agents, typed state, tools
   ├─ workers/      — Celery tasks (training, EDA) — isolated execution
   └─ schemas/      — Pydantic request/response schemas
        │
        ├─ PostgreSQL (metadata) + local storage/ (files/models)
        ├─ Redis + Celery (background jobs)
        └─ MLflow (experiment tracking, optional)
```

**Data flow (canonical workflow):**
Upload → Dataset profile (EDA) → Preprocessing config (fit ONLY on train split, no leakage) → Train (CV + search, budget-limited) → Evaluate (real metrics) → Explain (SHAP / feature importance, ya clear "not available") → Registry (versioned model) → Deployment package (FastAPI code + Dockerfile + requirements + README, download only — no auto external deploy).

**LLM provider (Dani's decision, 13 Nov 2026): Gemini is primary** — `LLM_PROVIDER=gemini`, model `gemini-2.0-flash` (configurable in `.env`), key from Google AI Studio. OpenAI/Ollama remain optional fallbacks. Core ML (upload/EDA/train/evaluate) works with NO key; only AI Assistant/agents need Gemini. Key kabhi code mein hardcode nahi — sirf `.env` mein.

**Agents:** Central LangGraph orchestrator routes to 7 specialized agents. Har agent ke typed input/output, dedicated tools, error handling, logging. Expensive training/deployment se pehle human approval checkpoint.

**Security:** .env config, file type/size limits, input validation, dataset isolation per project, API keys kabhi expose nahi, structured logging, timeouts/resource limits.

## 3. Database (Phase 3 mein implement hoga)

Users, Projects, Datasets, DatasetColumns/Profiles, PreprocessingConfigs, Experiments, TrainingRuns, ModelArtifacts, ModelVersions, EvaluationMetrics, Conversations, Messages, AgentExecutions, BackgroundJobs, Reports. Proper FKs, indexes, migrations. Badi files DB mein nahi — `storage/` mein, DB mein sirf metadata reference.

## 4. Decisions / trade-offs (Phase 1)

- Postgres/Redis/MLflow Docker mein optional profiles — local dev SQLite + in-process fallback se bhi core kaam chalega.
- ChromaDB sirf tab jab semantic retrieval waqai chahiye — Phase 8 mein decide hoga, pehle nahi.
- XGBoost/SHAP optional dependencies — agar install na ho to baaki models kaam karte rahenge, UI mein clear message.
- Frontend pehle sirf dashboard/navigation (Phase 2), backend APIs uske baad (Phase 3) — taake UI contract pehle freeze ho.
