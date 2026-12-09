# MLForge AI — Docker one-command setup

## Quick start

Prerequisites: **Docker Desktop** (Windows/Mac) or Docker Engine + Compose v2
(Linux). 8 GB RAM is enough — CPU-only, no GPU.

```bash
# 1) From the project root (the folder with docker-compose.yml):
docker compose up --build
```

That's it. First build downloads several GB and takes a few minutes
(xgboost pulls a ~336 MB Nvidia wheel on Linux that CPU runs never use,
plus shap, imbalanced-learn and mlflow) — later builds are cached.

| Service  | URL                          |
|----------|------------------------------|
| Frontend | http://localhost:3000        |
| Backend  | http://localhost:8000        |
| API docs | http://localhost:8000/docs   |
| Health   | http://localhost:8000/health |

Stop with `Ctrl+C`, or `docker compose down` (your data stays — see below).

## Gemini key (optional, for the AI Workspace assistant)

Core ML (upload → EDA → train → evaluate → deploy) works with **no key**.
The AI Workspace assistant needs one to explain your data in words:

```bash
cp .env.example .env   # then edit .env: GEMINI_API_KEY=AIza...
docker compose up -d   # restart so the backend picks it up
```

Get a key at https://aistudio.google.com/app/apikey (free tier).
You can also set the key from the web app: **Settings → Gemini API key**.

## Your data persists

`./storage` is bind-mounted into the backend container
(`/app/storage`): datasets, the SQLite database, trained models and
reports survive `docker compose down` and rebuilds. To start completely
fresh, stop the stack and delete the folder:

```bash
docker compose down
rm -rf storage   # Windows PowerShell: Remove-Item -Recurse storage
```

## Common tasks

```bash
docker compose up --build -d   # run in the background
docker compose logs -f backend  # follow backend logs
docker compose logs -f frontend
docker compose down              # stop (data kept)
docker compose down -v           # stop AND delete the optional pgdata/mlflowdata volumes
```

## Remote host (backend not on localhost)

The frontend bakes the API URL into its build, so a different host needs
a rebuild with the build arg:

```bash
NEXT_PUBLIC_API_URL=http://192.168.1.10:8000 docker compose up --build
```

## Optional full stack (Postgres + Redis + MLflow)

The default stack uses SQLite and local files — recommended for one
machine. For the production-like setup:

```bash
docker compose --profile full up --build
# then point the backend at Postgres, e.g. in .env:
# DATABASE_URL=postgresql+psycopg://mlforge:change-me@db:5432/mlforge
```

## Troubleshooting

- **Port already in use** — change the host port in `.env`
  (`API_PORT=8001`) or stop the local dev server first.
- **Frontend shows empty lists / connection errors** — the backend
  healthcheck must pass first; check `docker compose logs backend`.
  If you changed `NEXT_PUBLIC_API_URL`, you must rebuild
  (`docker compose up --build`).
- **Build is slow / out of disk** — the backend image is large
  (ML stack + xgboost). Free a few GB and retry; the cache makes the
  second attempt much faster.
- **Key not working** — check `docker compose exec backend env |
  grep GEMINI` shows the key is set (it prints only the variable name
  here — never paste the key itself into logs or chat).

## Verification status

> Docker builds are **NOT verified in the MLForge sandbox** (no Docker
> installed there). The compose file is validated by YAML parsing and
> manual review, and the Dockerfiles match the local dev setup
> (Python 3.12 + `requirements.txt`, Node 24 + `npm ci` + `next build`).
> Please run `docker compose up --build` on your machine and report any
> error — the first real Docker run is the true test.
