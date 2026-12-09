from pydantic import BaseModel, Field


class PreprocessRequest(BaseModel):
    target_column: str = Field(min_length=1)
    task: str = Field(default="classification", pattern="^(classification|regression)$")
    test_size: float = Field(default=0.2, ge=0.05, le=0.5)
    random_state: int = Field(default=42)
    stratify: bool = Field(default=True)
    drop_duplicates: bool = Field(default=True)
    outlier_handling: str = Field(default="none", pattern="^(none|clip|drop)$")
    numeric_impute: str = Field(default="median", pattern="^(mean|median|most_frequent)$")
    numeric_scaling: str = Field(default="standard", pattern="^(standard|minmax|none)$")
    categorical_encoding: str = Field(default="onehot", pattern="^(onehot|ordinal)$")
    text_handling: str = Field(default="tfidf", pattern="^(tfidf|onehot|drop)$")
    tfidf_max_features: int = Field(default=1000, ge=10, le=10000)
    # High-cardinality guard: a categorical column with more distinct
    # values than this is dropped from the features instead of one-hot
    # encoded (default 50). Free-text columns are exempt (TF-IDF).
    max_onehot_categories: int = Field(default=50, ge=2, le=10000)
    balance: str = Field(default="none", pattern="^(none|undersample|oversample|smote)$")
    feature_selection: str = Field(default="none", pattern="^(none|kbest)$")
    kbest_k: int = Field(default=0, ge=0)


class PreprocessOut(BaseModel):
    config_id: str
    dataset_id: str
    summary: dict
