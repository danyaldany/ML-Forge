# MLForge AI — Testing Guide

## Backend (pytest) — 123 tests, all passing (19 Nov 2026)
```bash
cd backend
DATABASE_URL="sqlite:///./test-setup.db" .venv/bin/python -m pytest -q
```
Test files: `test_projects.py`, `test_datasets.py` (upload/profile/EDA),
`test_preprocessing.py` (leakage-free splits), `test_training.py` (zoo, search,
409 without preprocessing), `test_evaluation.py` (confusion matrix sums,
SHAP honesty), `test_assistant.py` (approval checkpoint, conversation
persistence), `test_registry.py` (versions, stage, download, MLflow status),
`test_deployment.py` (package contents + **generated API actually predicts**),
`test_e2e_workflow.py` (full pipeline in one run), `test_dataset_guard_phase_a/b/c/d.py`,
`test_high_cardinality_and_blank_strings.py`, `test_delete_endpoints.py`,
`test_model_charts.py`, `test_smart_features.py` (one-click fix, SHAP,
XGBoost + SMOTE, batch predict), `test_setup_features.py` (version v1.1.0,
Gemini key settings, assistant summary, PDF report).
SHAP (`shap==0.46.0`), XGBoost (`xgboost==3.0.2`) and `imbalanced-learn==0.13.0`
are installed in `backend/.venv` — install with `TMPDIR=$HOME/.tmp pip install`
if `/tmp` runs out of space (512 MB tmpfs). Use a UNIQUE test DB name per run;
never run two pytest suites in parallel on the same DB.
Delete `test-phase3.db` and `storage/datasets|preprocessed|models|mlruns|deployments`
contents after test runs — test data must never be presented as real user data.
Known warnings (harmless): one starlette/anyio deprecation, one sklearn
RandomizedSearchCV note, MLflow Pydantic deprecation warnings.

## Frontend
```bash
cd frontend
npm run typecheck   # tsc --noEmit
npm run build       # next build, 13/13 pages
npx eslint .        # 0 errors, 0 warnings (after Phase 11–12 fixes)
npm test            # Vitest — lib/store.test.ts, 3 tests
```

## Playwright E2E (17 tests)
Chromium is installed via `npx playwright install chromium`. The suite runs
serially (`workers: 1`) against a FRESH backend + production frontend —
specs share one backend and assert exact counts, so never run two suites
against the same DB. `NEXT_PUBLIC_API_URL` is baked into the frontend at
**build** time: the build must be made with the test backend's URL, or the
UI silently falls back to `http://localhost:8000`.
```bash
# One command (driver script — starts both servers, runs the suite, cleans up):
bash docs/setup-features/run-e2e.sh
# Manual equivalent:
# Terminal 1: backend on 8021 with a fresh DB
cd backend && DATABASE_URL="sqlite:///./test-e2e-setup.db" .venv/bin/python -m uvicorn app.main:app --port 8021
# Terminal 2: frontend prod on 3000 (build with the test API URL!)
cd frontend && NEXT_PUBLIC_API_URL=http://127.0.0.1:8021 npm run build
cd frontend && NEXT_PUBLIC_API_URL=http://127.0.0.1:8021 npm run start -- -p 3000
# Terminal 3:
cd frontend && npx playwright test
```
Specs: `smoke.spec.ts` (all 10 sidebar pages render their h1), `dashboard.spec.ts`
(counts + delete flows), `eda-display.spec.ts`, `model-charts.spec.ts`,
`smart-features.spec.ts`, `setup-features.spec.ts` (version v1.1.0, explain-my-data,
PDF button, dark + light screenshots). Each spec cleans up its own dataset +
project so the next file starts clean. (One test bug found during Phase 11: the `/`
heading is "Overview", not "MLForge AI" — fixed in the spec.)

## Live E2E (manual, curl)
The full flow was verified live after every phase with curl against a fresh
server port: project → upload → profile (122 rows) → preprocess (96/24) →
train (best LogReg F1 0.511) → evaluation (CM sum 24) → explain → registry
(download 503,545 bytes) → deployment package → generated API `/predict`
(prediction 0, probs [0.673, 0.327]).

## Known environment quirks (recorded, not hidden)
- Sandbox sets `http_proxy`/`no_proxy` with `[::1]` entries; httpx 0.28.1
  mis-parses them for localhost URLs — tests that call localhost over httpx
  use `httpx.Client(trust_env=False)`. curl is unaffected.
- Docker is **not** installed in the dev sandbox: Dockerfiles were verified
  by content + by running the generated app directly; `docker build` must be
  run on a machine with Docker.
- Next.js was upgraded 15.1.7 → 15.1.8 to fix CVE-2025-66478 (see roadmap).
- SHAP and XGBoost ARE installed in the venv since the smart features
  (19 Nov 2026: shap==0.46.0, xgboost==3.0.2, imbalanced-learn==0.13.0):
  the API still reports them honestly as unavailable with reasons if the
  imports fail, never fakes their output. On Linux, pip also pulls the
  ~336 MB nvidia-nccl-cu12 wheel as an xgboost dependency (unused on CPU);
  set TMPDIR under home for big installs (`/tmp` is a 512 MB tmpfs).
  NEXT_PUBLIC_API_URL is inlined at Next.js BUILD time — pass it to
  `npm run build`, not only to `npm run start`, or the UI falls back to
  http://localhost:8000.
