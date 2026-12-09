# MLForge AI — Agent Architecture (Phase 8)

## Orchestrator
`backend/app/orchestrator/graph.py` builds a **LangGraph `StateGraph`** with a
typed state (`AgentState`: message, dataset_id, project_id, target_column,
task, approved, intent, reply, needs_approval, status, logs, tool_results).

Flow: `router` → conditional edge → one agent node → END. Every node logs
its execution; logs are persisted as `AgentExecution` rows.

## Router
`classify_intent()` in `backend/app/core/llm.py`:
- **Gemini first** (if `GEMINI_API_KEY` is set): `gemini-2.0-flash` classifies
  the request into `analyze | preprocess | train | evaluate | explain | deploy | chat`.
- **Fallback:** deterministic rule-based keyword routing. No fake LLM.
- Target column is extracted from phrases like "target churned" as a hint only.

## The 7 agents (nodes)
| Agent | Node | What it does |
|---|---|---|
| Dataset Intelligence | `dataset` | Calls the Phase 4 profiler on the selected dataset; replies with real rows/columns/missing/duplicates |
| Preprocessing | `preprocess` | Runs the Phase 5 pipeline with default config (needs a target column, otherwise asks) |
| AutoML Training | `train` | **Human approval checkpoint:** without `approved=true` it stops at `awaiting_approval`. With approval it preprocesses if needed, then trains via the Phase 6 trainer |
| Evaluation | `evaluate` | Runs Phase 7 evaluation on the latest experiment |
| Explainability | `explain` | Runs Phase 7 explainability on the best model |
| Deployment | `deploy` | Points to the Deployment page / package generation (Phase 10). Never deploys anything |
| Engineering Assistant | `assistant` | General ML chat. Gemini if a key is set, otherwise an honest capability list |

## Tools
`backend/app/agents/tools.py` — `analyze_dataset`, `preprocess_dataset`,
`train_dataset`, `evaluate_latest`, `explain_best`. Every tool calls the
**real** Phase 4–7 engines. No tool ever invents a result. Training tools
also register the model (Phase 9) and log to MLflow.

## LLM client
`backend/app/core/llm.py` — direct Generative Language API calls via httpx
(no heavy SDK). Key read only from settings (`.env`), never logged, never
sent anywhere except Google's API. `gemini_available()` / `gemini_generate()`
return `(text, error)` — errors are reported, not hidden.

## Persistence
`Conversation` + `Message` (user/assistant) + `AgentExecution` (per node,
status + log) — see `DATABASE_SCHEMA.md`.
