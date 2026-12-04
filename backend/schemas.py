from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    url: str = Field(..., min_length=3, max_length=2048, description="URL to scan")


class BatchPredictRequest(BaseModel):
    urls: List[str] = Field(..., min_length=1, max_length=100)


class RiskSignal(BaseModel):
    feature: str
    value: float | int
    severity: Literal["low", "medium", "high"]
    reason: str


class PredictionResponse(BaseModel):
    url: str
    verdict: Literal["phishing", "legitimate"]
    phishing_probability: float
    risk_score: int = Field(..., ge=0, le=100)
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    threshold_used: float
    explanations: List[RiskSignal]
    features: Dict[str, float | int]
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    total: int
    phishing_count: int
    legitimate_count: int
    results: List[PredictionResponse]


class HistoryItem(BaseModel):
    id: int
    url: str
    verdict: str
    phishing_probability: float
    risk_score: int
    risk_level: str
    created_at: str


class HistoryResponse(BaseModel):
    total_scans: int
    phishing_scans: int
    legitimate_scans: int
    recent: List[HistoryItem]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    feature_count: Optional[int] = None
    threshold: Optional[float] = None