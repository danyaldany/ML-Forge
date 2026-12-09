"""Phase 8 — AI Workspace API. Runs the LangGraph orchestrator and persists
the conversation (Conversation + Message + AgentExecution rows)."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.llm import gemini_available
from app.database.base import get_db
from app.database.models import AgentExecution, Conversation, Dataset, Message
from app.orchestrator.graph import run_agent
from app.schemas.assistant import ChatOut, ChatRequest
from app.services.assistant_context import build_dataset_summary, explain_with_gemini

router = APIRouter(prefix="/assistant", tags=["assistant"])


class ExplainDataRequest(BaseModel):
    dataset_id: str
    target_column: str | None = None


@router.get("/summary")
def dataset_summary(dataset_id: str, target_column: str | None = None,
                    db: Session = Depends(get_db)):
    """Real-data summary for one dataset: profile numbers, target
    distribution, leakage warnings, latest experiment, next step.
    Works with no Gemini key — the summary is computed, not generated."""
    summary = build_dataset_summary(db, dataset_id, target_column)
    if "error" in summary:
        raise HTTPException(status_code=404, detail=summary["error"])
    return summary


@router.post("/explain-data")
def explain_data(payload: ExplainDataRequest, db: Session = Depends(get_db)):
    """Gemini narrates the real-data summary (key required for the AI
    part). Without a key, returns the computed summary + next step and
    says clearly where to set the key — never a pretended answer."""
    summary = build_dataset_summary(db, payload.dataset_id, payload.target_column)
    if "error" in summary:
        raise HTTPException(status_code=404, detail=summary["error"])
    if not gemini_available():
        return {"gemini_configured": False,
                "message": ("Gemini API key is not set — set it in Settings (or backend/.env) to get AI "
                            "explanations. The summary below is computed from your real dataset."),
                "summary": summary}
    text, err = explain_with_gemini(summary)
    if text is None:
        return {"gemini_configured": True, "message": f"Gemini did not answer: {err}",
                "summary": summary}
    return {"gemini_configured": True, "explanation": text, "summary": summary}


@router.post("/chat", response_model=ChatOut)
def chat(payload: ChatRequest, db: Session = Depends(get_db)):
    if payload.dataset_id:
        if not db.get(Dataset, payload.dataset_id):
            raise HTTPException(status_code=404, detail="Dataset not found")
    conv = None
    if payload.conversation_id:
        conv = db.get(Conversation, payload.conversation_id)
    if not conv:
        conv = Conversation(project_id=payload.project_id, title=payload.message[:80])
        db.add(conv)
        db.commit()
        db.refresh(conv)
    db.add(Message(conversation_id=conv.id, role="user", content=payload.message))
    db.commit()
    result = run_agent(payload.message, dataset_id=payload.dataset_id, project_id=payload.project_id,
                       target_column=payload.target_column, task=payload.task, approved=payload.approved)
    db.add(Message(conversation_id=conv.id, role="assistant", content=result["reply"]))
    for log in result["logs"]:
        agent_name = log.split(":")[0] if ":" in log else "orchestrator"
        db.add(AgentExecution(conversation_id=conv.id, agent_name=agent_name, status=result["status"], log=log))
    db.commit()
    return ChatOut(conversation_id=conv.id, intent=result["intent"], reply=result["reply"],
                   needs_approval=result["needs_approval"], status=result["status"],
                   logs=result["logs"], tool_results=result["tool_results"])


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, db: Session = Depends(get_db)):
    conv = db.get(Conversation, conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    msgs = db.query(Message).filter(Message.conversation_id == conversation_id).order_by(Message.created_at).all()
    return {"id": conv.id, "title": conv.title,
            "messages": [{"role": m.role, "content": m.content, "at": m.created_at} for m in msgs]}
