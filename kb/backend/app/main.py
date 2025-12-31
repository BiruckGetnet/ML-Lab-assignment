from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
# Prefer bundled models (Docker copies models/ to /app/models). Fallback to repo layout backend/models.
MODELS_DIR = (ROOT / "models") if (ROOT / "models").exists() else (ROOT / "backend" / "models")


def _load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)


def _load_feature_names(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Feature schema not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


DT_MODEL_PATH = MODELS_DIR / "decision_tree_pipeline.joblib"
LR_MODEL_PATH = MODELS_DIR / "logistic_regression_pipeline.joblib"
FEATURES_PATH = MODELS_DIR / "feature_names.json"


class PredictRequest(BaseModel):
    model: Literal["decision_tree", "logistic_regression"] = Field(
        description="Which model to use"
    )
    features: dict[str, float] = Field(
        description="Feature name -> numeric value mapping"
    )


class PredictResponse(BaseModel):
    model: str
    prediction: int
    probability: float | None


app = FastAPI(title="ML Inference API", version="1.0.0")

# Allow calls from a separately hosted frontend (e.g., Vercel)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    try:
        feature_names = _load_feature_names(FEATURES_PATH)
    except FileNotFoundError:
        feature_names = []

    return {
        "available_models": ["decision_tree", "logistic_regression"],
        "num_features": len(feature_names),
        "feature_names": feature_names,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        feature_names = _load_feature_names(FEATURES_PATH)
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=500,
            detail=str(e) + ". Train/export models first (see notebook).",
        )

    model_path = DT_MODEL_PATH if req.model == "decision_tree" else LR_MODEL_PATH

    try:
        model = _load_model(model_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Build a single-row matrix aligned to training-time feature order
    x = np.array([[float(req.features.get(name, np.nan)) for name in feature_names]])

    pred = int(model.predict(x)[0])

    proba: float | None = None
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(x)[0]
        # For binary classification: probability of the positive class
        proba = float(p[1]) if len(p) > 1 else float(p[0])

    return PredictResponse(model=req.model, prediction=pred, probability=proba)
