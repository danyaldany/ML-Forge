from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class DatasetCreate(BaseModel):
    """Phase 3: metadata only. Real file upload lands in Phase 4."""
    project_id: str = Field(min_length=1)
    name: str = Field(min_length=1, max_length=300)
    file_type: str = Field(default="csv", pattern="^(csv|xlsx|json)$")


class FixPreviewRequest(BaseModel):
    """One-click dataset fix (smart features, Nov 2026): the target is
    needed for the leakage scan and the class-balance counts."""
    target_column: str = Field(min_length=1)
    task: str = Field(default="classification", pattern="^(classification|regression)$")


class FixApplyRequest(BaseModel):
    """Apply selected fixes from a preview plan. Only the listed fix ids
    are applied; balancing is an explicit opt-in (default none)."""
    target_column: str = Field(min_length=1)
    task: str = Field(default="classification", pattern="^(classification|regression)$")
    fix_ids: list[str] = Field(default_factory=list)
    balance: str = Field(default="none", pattern="^(none|undersample|oversample)$")


class DatasetOut(BaseModel):
    id: str
    project_id: str
    name: str
    filename: str
    file_type: str
    rows: int
    columns_count: int
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
