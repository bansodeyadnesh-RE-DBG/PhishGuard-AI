from pathlib import Path
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.database import ScanDatabase
from backend.predictor import PhishGuardPredictor
from backend.schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    HealthResponse,
    HistoryResponse,
    PredictionResponse,
    PredictRequest,
)

predictor = PhishGuardPredictor()
db = ScanDatabase()


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor.load()
    db.init_db()
    yield


app = FastAPI(
    title="PhishGuard AI API",
    description="ML-powered phishing URL detection, risk scoring, and explanation service.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(FRONTEND_DIR / "index.html")

@app.get("/health", response_model=HealthResponse)
def health_check():
    return {
        "status": "ok" if predictor.is_loaded else "degraded",
        "model_loaded": predictor.is_loaded,
        "model_name": predictor.metadata.get("model_name"),
        "feature_count": len(predictor.feature_names),
        "threshold": predictor.threshold,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_url(payload: PredictRequest):
    try:
        result = predictor.predict_one(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    db.log_scan(
        url=result["url"],
        verdict=result["verdict"],
        phishing_probability=result["phishing_probability"],
        risk_score=result["risk_score"],
        risk_level=result["risk_level"],
    )
    return result


@app.post("/batch-predict", response_model=BatchPredictionResponse)
def batch_predict_urls(payload: BatchPredictRequest):
    results = []
    for url in payload.urls:
        try:
            res = predictor.predict_one(url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid URL '{url}': {exc}") from exc

        db.log_scan(
            url=res["url"],
            verdict=res["verdict"],
            phishing_probability=res["phishing_probability"],
            risk_score=res["risk_score"],
            risk_level=res["risk_level"],
        )
        results.append(res)

    phishing_count = sum(1 for r in results if r["verdict"] == "phishing")
    return {
        "total": len(results),
        "phishing_count": phishing_count,
        "legitimate_count": len(results) - phishing_count,
        "results": results,
    }


@app.get("/history", response_model=HistoryResponse)
def get_scan_history(limit: int = Query(default=20, ge=1, le=200)):
    return db.get_history(limit=limit)