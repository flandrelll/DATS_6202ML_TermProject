"""HW10 Part B — serve the saved conditional flight-delay Ridge pipeline.

From the dashboard project root, run:
    python -m uvicorn server.main:app --reload

Expected files:
    models/ridge_delay_v1.joblib
    models/ridge_delay_v1_metadata.json

Only load joblib files produced by you or another trusted source.
"""

from __future__ import annotations

import json
from datetime import date, datetime, time
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ridge_delay_v1.joblib"
METADATA_PATH = ROOT / "models" / "ridge_delay_v1_metadata.json"

# Exact feature names/order used by the saved training pipeline.
FEATURE_COLUMNS = [
    "OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "departure_minutes",
    "arrival_minutes", "CRS_ELAPSED_TIME", "DISTANCE", "month", "day_of_week",
]
# Match the dashboard's supported airport coverage. Only the 25 airports used
# in the original study are offered here.
AIRPORTS = {
    "DEN", "PHX", "LAX", "SFO", "SEA", "DFW", "IAH", "AUS", "SAT", "ABQ",
    "ORD", "MSP", "DTW", "MCI", "OMA", "BOS", "JFK", "PHL", "BWI", "BUF",
    "ATL", "CLT", "MCO", "TPA", "RDU",
}

IATACode = Annotated[str, StringConstraints(strip_whitespace=True, to_upper=True, pattern=r"^[A-Z]{3}$")]
CarrierCode = Annotated[str, StringConstraints(strip_whitespace=True, to_upper=True, pattern=r"^[A-Z0-9]{2,3}$")]


class FlightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "example": {
            "carrier": "AA", "origin": "JFK", "destination": "LAX",
            "flight_date": "2026-11-25", "scheduled_departure": "14:00",
            "scheduled_arrival": "17:30", "scheduled_elapsed_minutes": 390,
            "distance_miles": 2475,
        }
    })

    carrier: CarrierCode = Field(description="BTS OP_UNIQUE_CARRIER, not a flight number")
    origin: IATACode
    destination: IATACode
    flight_date: date
    scheduled_departure: time = Field(description="HH:MM, departure airport local time")
    scheduled_arrival: time = Field(description="HH:MM, arrival airport local time")
    scheduled_elapsed_minutes: Annotated[int, Field(gt=0, le=1440)]
    distance_miles: Annotated[float, Field(gt=0, le=10000)]

    @field_validator("scheduled_departure", "scheduled_arrival")
    @classmethod
    def whole_minute_local_time(cls, value: time) -> time:
        if value.tzinfo is not None or value.second or value.microsecond:
            raise ValueError("Use local HH:MM without timezone or seconds")
        return value

    @model_validator(mode="after")
    def route_check(self) -> "FlightRequest":
        if self.origin == self.destination:
            raise ValueError("origin and destination must differ")
        if self.origin not in AIRPORTS or self.destination not in AIRPORTS:
            raise ValueError("origin and destination must be among the 25 supported airports")
        return self


class PredictionResponse(BaseModel):
    prediction_type: Literal["conditional_delay_regression"]
    predicted_delay_minutes: float
    condition: str
    model_version: str
    validation_mae_minutes: float | None
    validation_rmse_minutes: float | None
    confidence: None = Field(default=None, description="Regression has no calibrated classification confidence")


@lru_cache(maxsize=1)
def load_artifacts():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")
    # Never load untrusted .joblib files: deserialization can run arbitrary code.
    model = joblib.load(MODEL_PATH)
    with METADATA_PATH.open("r", encoding="utf-8") as fp:
        metadata = json.load(fp)
    saved_features = metadata.get("feature_columns")
    if saved_features != FEATURE_COLUMNS:
        raise ValueError("Saved model feature list does not match server feature list")
    if metadata.get("prediction_type") != "conditional_delay_regression":
        raise ValueError("Unexpected model prediction type")
    return model, metadata


def build_model_frame(payload: FlightRequest) -> pd.DataFrame:
    """Match build_features() in the user's training script exactly."""
    record = {
        "OP_UNIQUE_CARRIER": payload.carrier,
        "ORIGIN": payload.origin,
        "DEST": payload.destination,
        "departure_minutes": payload.scheduled_departure.hour * 60 + payload.scheduled_departure.minute,
        "arrival_minutes": payload.scheduled_arrival.hour * 60 + payload.scheduled_arrival.minute,
        "CRS_ELAPSED_TIME": payload.scheduled_elapsed_minutes,
        "DISTANCE": payload.distance_miles,
        "month": payload.flight_date.month,
        "day_of_week": payload.flight_date.weekday(),  # Monday=0, pandas convention
    }
    return pd.DataFrame([record], columns=FEATURE_COLUMNS)


app = FastAPI(
    title="Flight Delay Prediction API",
    description=(
        "Conditional regression: estimated arrival delay duration **if a flight arrives "
        "at least 15 minutes late**. This endpoint does NOT predict whether a flight "
        "will be delayed or return a delay probability."
    ),
    version="1.0.0",
)


@app.get("/health")
def health():
    try:
        load_artifacts()
    except Exception as exc:
        return {"status": "model_unavailable", "detail": type(exc).__name__}
    return {"status": "ok", "model_loaded": True}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: FlightRequest) -> PredictionResponse:
    try:
        model, metadata = load_artifacts()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Model files unavailable or incompatible") from exc

    inputs = build_model_frame(request)
    try:
        raw_prediction = float(model.predict(inputs)[0])
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Model prediction failed") from exc

    if not np.isfinite(raw_prediction):
        raise HTTPException(status_code=500, detail="Model produced a non-finite result")

    # Same lower bound that was used when reporting validation MAE/RMSE.
    predicted_minutes = max(raw_prediction, float(metadata.get("minimum_prediction_minutes", 15)))
    return PredictionResponse(
        prediction_type="conditional_delay_regression",
        predicted_delay_minutes=round(predicted_minutes, 2),
        condition="Arrival delay >= 15 minutes (conditional estimate, not a delay probability)",
        model_version=str(metadata.get("model_version", "v1")),
        validation_mae_minutes=metadata.get("validation_mae_minutes"),
        validation_rmse_minutes=metadata.get("validation_rmse_minutes"),
        confidence=None,
    )
