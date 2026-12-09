from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    dataset_id: str | None = None
    project_id: str | None = None
    target_column: str | None = None
    task: str = Field(default="classification", pattern="^(classification|regression)$")
    approved: bool = Field(default=False, description="Human approval for expensive jobs (training).")
    conversation_id: str | None = None


class ChatOut(BaseModel):
    conversation_id: str
    intent: str
    reply: str
    needs_approval: bool
    status: str
    logs: list[str]
    tool_results: dict
