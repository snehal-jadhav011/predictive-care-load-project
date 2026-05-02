from datetime import datetime
import json
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np


# ------------------------------------------------------------
# Logging setup
# ------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ------------------------------------------------------------
# FastAPI app
# ------------------------------------------------------------
app = FastAPI(
    title="Care Load Forecasting API",
    description="Production-style API for HHS/UAC care-load and discharge-demand forecasting.",
    version="2.0"
)


DATA_PATH = "HHS_Unaccompanied_Alien_Children_Program.csv"
VALID_TARGETS = ["hhs_care", "hhs_discharge"]


# ------------------------------------------------------------
# Request schema
# ------------------------------------------------------------
class PredictionRequest(BaseModel):
    target: str = Field(default="hhs_care", description="hhs_care or hhs_discharge")
    horizon: int = Field(default=14, ge=1, le=30, description="Forecast horizon from 1 to 30 days")


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------
def log_prediction(target, horizon, result):
    with open("prediction_logs.txt", "a") as f:
        log_entry = {
            "timestamp": str(datetime.now()),
            "target": target,
            "horizon": horizon,
            "result": result
        }
        f.write(json.dumps(log_entry) + "\n")


def clean_numeric(series):
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("*", "", regex=False)
        .replace({"nan": np.nan, "None": np.nan, "": np.nan})
        .pipe(pd.to_numeric, errors="coerce")
    )


def load_data():
    df = pd.read_csv(DATA_PATH)

    df = df.rename(columns={
        "Date": "date",
        "Children in HHS Care": "hhs_care",
        "Children discharged from HHS Care": "hhs_discharge"
    })

    required_cols = ["date", "hhs_care", "hhs_discharge"]

    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise HTTPException(
            status_code=500,
            detail=f"Missing required dataset columns: {missing_cols}"
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["hhs_care"] = clean_numeric(df["hhs_care"])
    df["hhs_discharge"] = clean_numeric(df["hhs_discharge"])

    df = df.dropna(subset=["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df = df.set_index("date")

    df = df.asfreq("D")

    df[["hhs_care", "hhs_discharge"]] = (
        df[["hhs_care", "hhs_discharge"]]
        .interpolate()
        .ffill()
        .bfill()
    )

    return df


def moving_average_forecast(df, target, horizon):
    recent_avg = df[target].tail(7).mean()

    future_dates = pd.date_range(
        df.index.max() + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )

    predictions = []

    for i, date in enumerate(future_dates, start=1):
        predictions.append({
            "day": i,
            "date": str(date.date()),
            "forecast": round(float(recent_avg), 2)
        })

    return predictions


# ------------------------------------------------------------
# API endpoints
# ------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "care-load-forecasting-api",
        "timestamp": datetime.utcnow().isoformat()
    }


@app.get("/model-info")
def model_info():
    return {
        "api_version": "2.0",
        "model_name": "7-Day Moving Average Baseline",
        "model_type": "time-series baseline",
        "available_targets": VALID_TARGETS,
        "max_horizon_days": 30,
        "status": "ready"
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    logging.info(
        f"Prediction request received: target={request.target}, horizon={request.horizon}"
    )

    if request.target not in VALID_TARGETS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid target. Choose one of {VALID_TARGETS}"
        )

    df = load_data()

    predictions = moving_average_forecast(
        df=df,
        target=request.target,
        horizon=request.horizon
    )

    latest_value = float(df[request.target].iloc[-1])

    response = {
        "request": {
            "target": request.target,
            "horizon": request.horizon
        },
        "model": {
            "name": "7-Day Moving Average Baseline",
            "version": "2.0",
            "generated_at": datetime.utcnow().isoformat()
        },
        "latest_observed_value": round(latest_value, 2),
        "predictions": predictions
    }

    log_prediction(
        target=request.target,
        horizon=request.horizon,
        result=response
    )

    logging.info("Prediction completed successfully")

    return response