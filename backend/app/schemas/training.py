from pydantic import BaseModel, Field


class TrainRequest(BaseModel):
    task: str = Field(default="classification", pattern="^(classification|regression)$")
    models: list[str] = Field(default_factory=list, description="Empty = recommended defaults (logistic_regression + random_forest for classification; linear_regression + random_forest_regressor for regression).")
    cv_folds: int = Field(default=3, ge=2, le=5)
    search: str = Field(default="none", pattern="^(none|random)$")
    random_state: int = Field(default=42)
    max_models: int = Field(default=7, ge=1, le=7)
    metric: str = Field(default="f1", description="Metric used to pick the best model in the comparison (f1 for classification, r2 for regression).")


class TrainOut(BaseModel):
    experiment_id: str
    dataset_id: str
    task: str
    results: list[dict]
    skipped: list[dict]
    best_model: str
    best_metric: str
    best_value: float
    selection_note: str
