"""Phase 8 — LangGraph orchestrator.
StateGraph nodes = the 7 specialized agents. Router classifies intent
(Gemini if a key is set, rule-based fallback otherwise). Training and
deployment are expensive, so the train node stops at a human approval
checkpoint when approved=False. Every node logs its execution; every
result comes from the real backend tools, never invented.
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.agents import tools as agent_tools
from app.core.llm import classify_intent, gemini_available, gemini_generate


class AgentState(TypedDict, total=False):
    message: str
    dataset_id: str | None
    project_id: str | None
    target_column: str | None
    task: str
    approved: bool
    intent: str
    reply: str
    needs_approval: bool
    status: str
    logs: list[str]
    tool_results: dict


def _log(state: AgentState, line: str) -> AgentState:
    state["logs"] = [*state.get("logs", []), line]
    return state


def router_node(state: AgentState) -> AgentState:
    intent, target = classify_intent(state["message"])
    state["intent"] = intent
    if target and not state.get("target_column"):
        state["target_column"] = target
    state["status"] = "routed"
    return _log(state, f"orchestrator: intent={intent} (gemini={'yes' if gemini_available() else 'no — rule-based fallback'})")


def _need_dataset(state: AgentState) -> str | None:
    if not state.get("dataset_id"):
        state["reply"] = "Pehle ek dataset upload karo (Datasets page se), phir main us par kaam kar sakta hoon."
        state["status"] = "needs_dataset"
        return state["reply"]
    return None


def dataset_node(state: AgentState) -> AgentState:
    if _need_dataset(state):
        return state
    from app.database.base import SessionLocal
    db = SessionLocal()
    try:
        result, log = agent_tools.analyze_dataset(db, state["dataset_id"])  # type: ignore[arg-type]
    finally:
        db.close()
    state["tool_results"] = {"analyze": result}
    if "error" in result:
        state["reply"] = result["error"]
    else:
        p = result["profile"]
        state["reply"] = (f"Dataset {result['dataset']}: {p['shape']['rows']} rows, {p['shape']['columns']} columns. "
                          f"Missing: {sum(p['missing'].values())} values, duplicates: {p['duplicate_rows']}. "
                          f"Columns: {', '.join(c['name'] for c in p['columns'])}. Quality: {' '.join(p['quality_checks'])}")
    state["status"] = "done"
    return _log(state, log)


def preprocess_node(state: AgentState) -> AgentState:
    if _need_dataset(state):
        return state
    target = state.get("target_column")
    if not target:
        state["reply"] = "Preprocessing ke liye target column batao — jaise 'target churned' likh kar dobara bhejo."
        state["status"] = "needs_target"
        return state
    from app.database.base import SessionLocal
    db = SessionLocal()
    try:
        result, log = agent_tools.preprocess_dataset(db, state["dataset_id"], target, state.get("task", "classification"))  # type: ignore[arg-type]
    finally:
        db.close()
    state["tool_results"] = {"preprocess": result}
    if "error" in result:
        state["reply"] = result["error"]
    else:
        s = result["summary"]
        state["reply"] = (f"Preprocessing ho gayi: {s['rows_before']} → {s['rows_after_cleaning']} rows "
                          f"(duplicates {s['duplicates_dropped']}), train {s['train_rows']}, test {s['test_rows']}, "
                          f"features {s['n_features']}. {s['leakage_note']}")
    state["status"] = "done"
    return _log(state, log)


def train_node(state: AgentState) -> AgentState:
    if _need_dataset(state):
        return state
    # HUMAN APPROVAL CHECKPOINT — expensive job, never starts without approval
    if not state.get("approved"):
        state["needs_approval"] = True
        state["status"] = "awaiting_approval"
        state["reply"] = ("Training shuru karne se pehle tumhari approval chahiye — ye CPU par models train karega. "
                          "Approve karne ke liye dobara 'train' bhejo aur approval do (UI mein Approve button).")
        return _log(state, "train_agent: awaiting human approval")
    from app.database.base import SessionLocal
    db = SessionLocal()
    try:
        # Ensure preprocessing exists; if not and target known, run it first
        from app.database.models import PreprocessingConfig
        prep = db.query(PreprocessingConfig).filter(PreprocessingConfig.dataset_id == state["dataset_id"]).first()
        if not prep:
            target = state.get("target_column")
            if not target:
                state["reply"] = "Training ke liye pehle target column batao — jaise 'target churned'."
                state["status"] = "needs_target"
                return state
            result, log = agent_tools.preprocess_dataset(db, state["dataset_id"], target, state.get("task", "classification"))  # type: ignore[arg-type]
            _log(state, log)
        result, log = agent_tools.train_dataset(db, state["dataset_id"], state.get("task", "classification"))  # type: ignore[arg-type]
    finally:
        db.close()
    state["tool_results"] = {"train": result}
    if "error" in result:
        state["reply"] = result["error"]
    else:
        state["reply"] = (f"Training ho gayi — best model: {result['best_model']} "
                          f"({result['best_value']:.3f}). Experiment: {result['experiment_id'][:8]}… "
                          f"Details ke liye 'evaluate' ya 'explain' likho.")
    state["status"] = "done"
    return _log(state, log)


def evaluate_node(state: AgentState) -> AgentState:
    if _need_dataset(state):
        return state
    from app.database.base import SessionLocal
    db = SessionLocal()
    try:
        result, log = agent_tools.evaluate_latest(db, state["dataset_id"])  # type: ignore[arg-type]
    finally:
        db.close()
    state["tool_results"] = {"evaluate": result}
    if "error" in result:
        state["reply"] = result["error"]
    else:
        lines = []
        for ev in result["evaluations"]:
            m = ev["test_metrics"]
            key = "f1" if "f1" in m else "r2"
            lines.append(f"{ev['model']}: {key} {m[key]:.3f} — {ev['overfitting']['note']}")
        state["reply"] = "Evaluation:\n" + "\n".join(lines)
    state["status"] = "done"
    return _log(state, log)


def explain_node(state: AgentState) -> AgentState:
    if _need_dataset(state):
        return state
    from app.database.base import SessionLocal
    db = SessionLocal()
    try:
        result, log = agent_tools.explain_best(db, state["dataset_id"])  # type: ignore[arg-type]
    finally:
        db.close()
    state["tool_results"] = {"explain": result}
    if "error" in result:
        state["reply"] = result["error"]
    else:
        top = result["permutation_importance"][:3]
        shap_note = "SHAP available hai." if result["shap"]["available"] else f"SHAP: {result['shap']['reason']}"
        state["reply"] = (f"Best model {result['model']} — top features: " +
                          ", ".join(f"{f['feature']} ({f['importance']:.3f})" for f in top) + f". {shap_note}")
    state["status"] = "done"
    return _log(state, log)


def deploy_node(state: AgentState) -> AgentState:
    state["reply"] = ("Deployment package Model Registry / Deployment page se generate hota hai — FastAPI prediction API, "
                      "Dockerfile aur requirements.txt ka zip download karo aur apne server par chalao. "
                      "External deploy tumhari approval ke baghair kabhi nahi hoga.")
    state["status"] = "done"
    return _log(state, "deployment_agent: package generation available via Deployment page")


def assistant_node(state: AgentState) -> AgentState:
    # General chat / ML explanation. Gemini if available, else honest capability list.
    if state.get("reply"):
        return state
    if gemini_available():
        text, err = gemini_generate(
            "You are MLForge AI, an ML engineering assistant. Answer briefly in Roman Urdu/English mix. "
            "Only explain ML concepts or guide the user; never invent dataset results or metrics.\n"
            f"User: {state['message']}")
        state["reply"] = text if text else f"Gemini se jawab nahi mila: {err}"
    else:
        state["reply"] = ("Main MLForge AI assistant hoon. Bina Gemini key ke main sirf real backend tools se kaam kar sakta hoon: "
                          "'analyze my dataset', 'preprocess', 'train models', 'evaluate', 'explain'. "
                          "Gemini key ke liye backend .env mein GEMINI_API_KEY set karo (Google AI Studio se). "
                          "Ya phir ML concept poochho — main basic guide de sakta hoon.")
    state["status"] = "done"
    return _log(state, "assistant_agent: replied")


def route(state: AgentState) -> str:
    return {"analyze": "dataset", "preprocess": "preprocess", "train": "train",
            "evaluate": "evaluate", "explain": "explain", "deploy": "deploy"}.get(state.get("intent", "chat"), "assistant")


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("dataset", dataset_node)
    graph.add_node("preprocess", preprocess_node)
    graph.add_node("train", train_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("explain", explain_node)
    graph.add_node("deploy", deploy_node)
    graph.add_node("assistant", assistant_node)
    graph.set_entry_point("router")
    graph.add_conditional_edges("router", route, {
        "dataset": "dataset", "preprocess": "preprocess", "train": "train",
        "evaluate": "evaluate", "explain": "explain", "deploy": "deploy", "assistant": "assistant",
    })
    for node in ("dataset", "preprocess", "train", "evaluate", "explain", "deploy", "assistant"):
        graph.add_edge(node, END)
    return graph.compile()


def run_agent(message: str, dataset_id: str | None = None, project_id: str | None = None,
              target_column: str | None = None, task: str = "classification", approved: bool = False) -> dict:
    state: AgentState = {
        "message": message, "dataset_id": dataset_id, "project_id": project_id,
        "target_column": target_column, "task": task, "approved": approved,
        "intent": "chat", "reply": "", "needs_approval": False, "status": "started",
        "logs": [], "tool_results": {},
    }
    result = build_graph().invoke(state)
    return {"intent": result.get("intent"), "reply": result.get("reply", ""),
            "needs_approval": result.get("needs_approval", False), "status": result.get("status", ""),
            "logs": result.get("logs", []), "tool_results": result.get("tool_results", {})}
