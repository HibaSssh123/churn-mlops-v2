"""API de prédiction du churn."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest,
)
from pydantic import BaseModel, Field

from src.preprocessing import FEATURES

PREDICTIONS = Counter(
    "churn_predictions_total", "Nombre de prédictions", ["result"]
)
LATENCY = Histogram("churn_prediction_seconds", "Durée d'une prédiction")


class Customer(BaseModel):
    age: int = Field(ge=18, le=100)
    gender: Literal["M", "F", "Other"]
    tenure: int = Field(ge=0, le=72)
    monthly_charges: float = Field(gt=0)


class Prediction(BaseModel):
    churn_probability: float
    churn: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
    app.state.bundle = joblib.load(path) if path.exists() else None
    yield


app = FastAPI(title="Churn API", lifespan=lifespan)


def get_bundle() -> dict:
    bundle = getattr(app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(503, "Modèle absent : lancez python -m src.train")
    return bundle


@app.get("/health")
def health():
    get_bundle()
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    bundle = get_bundle()
    with LATENCY.time():
        X = pd.DataFrame([customer.model_dump()])[FEATURES]
        proba = float(bundle["model"].predict_proba(X)[0, 1])
    churn = proba >= bundle["threshold"]
    PREDICTIONS.labels(result="churn" if churn else "stay").inc()
    return Prediction(churn_probability=round(proba, 4), churn=churn)


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
