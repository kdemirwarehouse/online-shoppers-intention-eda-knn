"""Minimal FastAPI service that scores a live session.

python -m shoppers.benchmark --feature-sets live_session   # trains + saves the model
uvicorn shoppers.api:app --reload
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import ROOT

MODEL_PATH = Path(os.getenv("SHOPPERS_MODEL", ROOT / "models" / "live_session.joblib"))

app = FastAPI(
    title="Shopper purchase-intent API",
    version="0.1.0",
    description="Scores a *live* session using only features available before it ends "
    "(PageValues / BounceRates / ExitRates are intentionally not accepted).",
)


class Session(BaseModel):
    Administrative: int = Field(ge=0, examples=[1])
    Administrative_Duration: float = Field(ge=0, examples=[40.0])
    Informational: int = Field(ge=0, examples=[0])
    Informational_Duration: float = Field(ge=0, examples=[0.0])
    ProductRelated: int = Field(ge=0, examples=[18])
    ProductRelated_Duration: float = Field(ge=0, examples=[640.0])
    SpecialDay: float = Field(ge=0, le=1, examples=[0.0])
    Month: Literal["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    OperatingSystems: int = Field(examples=[2])
    Browser: int = Field(examples=[2])
    Region: int = Field(examples=[1])
    TrafficType: int = Field(examples=[2])
    VisitorType: Literal["New_Visitor", "Returning_Visitor", "Other"]
    Weekend: bool = False


class Prediction(BaseModel):
    purchase_probability: float
    will_purchase: bool
    threshold: float
    model: str


@lru_cache(maxsize=1)
def _bundle() -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(503, f"model not found at {MODEL_PATH}; run shoppers.benchmark first")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(session: Session) -> Prediction:
    bundle = _bundle()
    row = pd.DataFrame([session.model_dump()])[bundle["features"]]
    row["Weekend"] = row["Weekend"].astype(int)
    proba = float(bundle["pipeline"].predict_proba(row)[0, 1])
    return Prediction(
        purchase_probability=round(proba, 4),
        will_purchase=proba >= bundle["threshold"],
        threshold=round(bundle["threshold"], 4),
        model=bundle["model"],
    )
