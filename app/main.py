"""FastAPI service for the delivery-time model, the cancellation-risk model and the
support assistant.

Run locally from the repository root:
    uvicorn app.main:app --host 0.0.0.0 --port 8000

Both saved pipelines start with src.features.build_features (wrapped in a
FunctionTransformer that carries the training-set restaurant counts), so a request is
transformed by exactly the same code that built the training matrix.
"""
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app import llm
from app.assistant import REFUSAL, handle_support_question, load_config
from mlops.monitoring import monitor
from src.features import FEATURES, RAW_INPUT_COLUMNS
from src.reporting import sha256_file

ETA_PATH = "models/eta_pipeline.joblib"
CANCEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"
EXPERIMENT_LOG = "experiments/experiment_log.csv"

state = {}


def _version(prefix, path):
    return f"{prefix}-{sha256_file(path)[:12]}"


@asynccontextmanager
async def lifespan(app):
    """Load every model once at start-up."""
    state["eta"] = joblib.load(ETA_PATH)
    state["cancel"] = joblib.load(CANCEL_PATH)
    with open(THRESHOLD_PATH) as handle:
        state["cancel_cfg"] = json.load(handle)
    final = pd.read_csv(EXPERIMENT_LOG).set_index("run_id").loc["FINAL"]
    state["eta_model"] = final["model"]
    state["eta_band"] = round(1.96 * float(final["test_rmse"]), 2)      # 95% band from test residuals
    state["eta_version"] = _version("eta", ETA_PATH)
    state["cancel_version"] = _version("cancel", CANCEL_PATH)
    state["assistant_cfg"] = load_config()
    yield
    state.clear()


app = FastAPI(title="Order Intelligence API", version="1.0.0", lifespan=lifespan)


# ---------------------------------------------------------------- request and response models
class OrderRequest(BaseModel):
    """Order-time inputs; the same raw columns the training pipelines consume."""
    restaurant_id: int = Field(ge=1, description="restaurant identifier (joins to restaurants.csv)")
    order_ts: datetime = Field(description="order time, e.g. 2026-03-14 19:30")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=50)
    rider_load: int = Field(ge=0, le=20)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]

    def frame(self):
        row = self.model_dump()
        row["order_ts"] = self.order_ts.strftime("%Y-%m-%d %H:%M:%S")
        return pd.DataFrame([row])[RAW_INPUT_COLUMNS]


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrails: dict


# ---------------------------------------------------------------- error accounting
@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    monitor.record_error()
    return JSONResponse(status_code=500, content={"detail": "internal error"})


@app.middleware("http")
async def count_validation_errors(request: Request, call_next):
    response = await call_next(request)
    if response.status_code == 422:
        monitor.record_error()
    return response


# ---------------------------------------------------------------- endpoints
@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    cfg = state["cancel_cfg"]
    return {
        "models": {
            "eta": {"name": f"delivery-time regression ({state['eta_model']})", "version": state["eta_version"],
                    "file": ETA_PATH, "output": "eta_minutes"},
            "cancel_risk": {"name": f"cancellation-risk classifier ({cfg['model'][4:]})",
                            "version": state["cancel_version"], "file": CANCEL_PATH, "threshold": cfg["threshold"]},
            "support_assistant": {"retriever": state["assistant_cfg"]["retriever"],
                                  "refusal_threshold": state["assistant_cfg"]["threshold"],
                                  "language_model": llm.MODEL, "backend": llm.backend_name()},
        },
        "request_fields": RAW_INPUT_COLUMNS,
        "engineered_features": FEATURES,
        "excluded_at_order_time": ["prep_time_min", "delivery_time_min", "refund_issued", "cancelled"],
        "monitoring": monitor.snapshot(),
    }


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(order: OrderRequest):
    start = time.perf_counter()
    eta = float(state["eta"].predict(order.frame())[0])
    latency = (time.perf_counter() - start) * 1000
    monitor.record_prediction("/predict/eta", state["eta_version"], round(eta, 3),
                              {"interval_95_half_width_min": state["eta_band"]}, latency)
    return {"eta_minutes": eta, "model_version": state["eta_version"]}


@app.post("/predict/cancel-risk", response_model=CancelResponse)
def predict_cancel(order: OrderRequest):
    start = time.perf_counter()
    proba = float(state["cancel"].predict_proba(order.frame())[0, 1])
    threshold = float(state["cancel_cfg"]["threshold"])
    flag = int(proba >= threshold)
    latency = (time.perf_counter() - start) * 1000
    monitor.record_prediction("/predict/cancel-risk", state["cancel_version"], {"flag": flag},
                              round(max(proba, 1 - proba), 4), latency, flagged=flag)
    return {"cancel_probability": proba, "flag": flag, "threshold": threshold,
            "model_version": state["cancel_version"]}


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(request: SupportRequest):
    start = time.perf_counter()
    try:
        result = handle_support_question(request.question)
    except Exception:                 # e.g. index or embedding model unavailable inside a container
        monitor.record_error()
        result = {"answer": REFUSAL, "refused": True, "sources": [],
                  "guardrails": {"blocked_by": "assistant unavailable (retrieval index or model missing)"}}
    latency = (time.perf_counter() - start) * 1000
    monitor.record_prediction("/support/ask", f"assistant-{llm.MODEL}", {"refused": result["refused"]},
                              result["guardrails"].get("top_similarity"), latency)
    return result
