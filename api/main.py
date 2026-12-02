"""Fraud-scoring REST API.

Run locally:   uvicorn api.main:app --reload        then open http://127.0.0.1:8000/docs
Run in Docker: docker build -t fraud-api . && docker run -p 8000:8000 fraud-api

Endpoints
  GET  /health     -> service status and model threshold
  POST /score      -> fraud probability, APPROVE/REVIEW decision and the top reasons
  POST /feedback   -> report a confirmed label (fraud or not) once it is known

On start-up the feature store is warmed with the 37 days of history before the test period
(if data/transactions.parquet exists), so customer/terminal features are realistic.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import DATA, LABEL_DELAY_DAYS, TERMINAL_WINDOWS, TEST  # noqa: E402
from online import load_scorer, seconds_since_start, warm_up       # noqa: E402

app = FastAPI(title="Real-time Card Fraud Scoring API", version="1.0")
scorer = load_scorer()
_warm = 0
if (DATA / "transactions.parquet").exists():
    tx = pd.read_parquet(DATA / "transactions.parquet")
    start = pd.Timestamp(TEST[0])
    hist = tx[(tx.TX_DATETIME < start) &
              (tx.TX_DATETIME >= start - pd.Timedelta(days=LABEL_DELAY_DAYS + max(TERMINAL_WINDOWS)))]
    warm_up(scorer, hist)
    _warm = len(hist)


class Transaction(BaseModel):
    transaction_id: int = Field(..., examples=[9_000_001])
    customer_id: int = Field(..., ge=0, examples=[2025])
    terminal_id: int = Field(..., ge=0, examples=[4120])
    amount: float = Field(..., ge=0, examples=[480.0])
    timestamp: datetime = Field(..., examples=["2018-08-29T14:05:00"])


class Feedback(BaseModel):
    transaction_id: int
    is_fraud: bool


@app.get("/health")
def health():
    return {"status": "ok", "threshold": scorer.threshold, "warm_transactions": _warm}


@app.post("/score")
def score(tx: Transaction):
    t0 = time.perf_counter()
    ts = pd.Timestamp(tx.timestamp)
    out = scorer.score(tx.transaction_id, tx.customer_id, tx.terminal_id, tx.amount, ts,
                       seconds_since_start(ts), explain=True)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return out


@app.post("/feedback")
def feedback(fb: Feedback):
    scorer.store.add_label(fb.transaction_id, int(fb.is_fraud))
    return {"status": "recorded"}
