# MLForge AI — Installation Guide

## Requirements
- Python 3.12+, Node.js 24+, npm 10+
- 8 GB RAM, CPU-only (no GPU needed)
- Docker (optional, only for running the generated deployment package or the compose stack)

## 1. Backend
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env   # then edit .env (see below)
uvicorn app.main:app --port 8000
```
Backend runs at `http://localhost:8000`, docs at `/docs`, health at `/health`.

## 2. Frontend
```bash
cd frontend
npm install
npm run dev        # dev on http://localhost:3000
# or production:
npm run build && npm run start
```
Set `NEXT_PUBLIC_API_URL` to the backend URL if it is not `http://localhost:8000`.

## 3. Environment variables (backend `.env`)
```ini
APP_NAME=MLForge AI
ENVIRONMENT=development
DATABASE_URL=sqlite:///../storage/mlforge.db   # or a Postgres URL
LLM_PROVIDER=gemini
GEMINI_API_KEY=            # optional — get one at https://aistudio.google.com/app/apikey
GEMINI_MODEL=gemini-2.0-flash
MAX_UPLOAD_MB=100
```
Core ML works with **no key**. Without a Gemini key the assistant uses
rule-based routing + real backend tools and says clearly that a key is needed.

## 4. Docker (optional)
```bash
docker compose up --build   # see docker-compose.yml (heavy services behind profiles)
```
Docker is **not** installed in the dev sandbox used for this build, so the
compose file was validated by YAML parsing only — run it on a machine with Docker.

## 5. First run (smoke test)
1. Open the frontend, create a project.
2. Upload `data/samples/churn_sample.csv` (122 rows, seeded defects: 2 duplicates, 6 missing ages).
3. EDA Studio → profile should show 122 rows, 2 duplicates, age missing 6.
4. Preprocess (target `churned`) → train 96 / test 24, 6 features.
5. AutoML Lab → train → best model by F1 (sample data is random noise, so
   scores are honestly low, ~0.5).
6. Experiments → confusion matrix sums to 24. Model Registry → download a `.joblib`.
7. Deployment → generate package → unzip → `uvicorn app:app --port 8000` → `/predict` works.
