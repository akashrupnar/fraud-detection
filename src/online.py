"""Real-time scoring: compute features for ONE incoming transaction from an in-memory
history (a tiny "feature store"), then score it with the trained model.

Mirrors src/features.py exactly (a unit test checks the two agree to 1e-9), so the model
sees the same features in production as it did in training.

Fraud labels arrive late: `add_label()` is called when a fraud is confirmed (in the API,
via POST /feedback). Terminal-risk features only count labels for transactions that are
more than LABEL_DELAY_DAYS old, exactly as in training.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field

import json

import numpy as np
import pandas as pd

import lightgbm as lgb

from config import CUSTOMER_WINDOWS, LABEL_DELAY_DAYS, MODELS, START_DATE, TERMINAL_WINDOWS
from features import FEATURES

DAY = 86400
EPOCH = pd.Timestamp(START_DATE)


def seconds_since_start(ts: pd.Timestamp) -> int:
    return int((ts - EPOCH).total_seconds())


MAX_CUST_WINDOW = max(CUSTOMER_WINDOWS) * DAY
MAX_TERM_WINDOW = (LABEL_DELAY_DAYS + max(TERMINAL_WINDOWS)) * DAY


@dataclass
class FeatureStore:
    customers: dict = field(default_factory=lambda: defaultdict(deque))   # id -> deque[(t, amount)]
    terminals: dict = field(default_factory=lambda: defaultdict(deque))   # id -> deque[[t, tx_id]]
    labels: dict = field(default_factory=dict)                            # tx_id -> 0/1

    def features(self, customer_id: int, terminal_id: int, amount: float, ts: pd.Timestamp,
                 t: int) -> dict:
        """Features for a transaction at time t (seconds), BEFORE it is added to history."""
        f = {"TX_AMOUNT": amount, "TX_HOUR": ts.hour, "TX_DURING_WEEKEND": int(ts.weekday() >= 5),
             "TX_DURING_NIGHT": int(ts.hour < 6)}

        hist = self.customers[customer_id]
        times = np.fromiter((h[0] for h in hist), float, len(hist))
        amts = np.fromiter((h[1] for h in hist), float, len(hist))
        for w in CUSTOMER_WINDOWS:
            m = times > t - w * DAY                       # window (t - w, t], plus current tx
            n = m.sum() + 1
            f[f"CUST_NB_TX_{w}D"] = float(n)
            f[f"CUST_AVG_AMOUNT_{w}D"] = (amts[m].sum() + amount) / n
        avg = f["CUST_AVG_AMOUNT_30D"]
        f["AMOUNT_VS_CUST_AVG_30D"] = amount / avg if avg > 0 else 1.0

        th = self.terminals[terminal_id]
        ttimes = np.fromiter((h[0] for h in th), float, len(th))
        tlabels = np.fromiter((self.labels.get(h[1], 0) for h in th), float, len(th))
        cutoff = t - LABEL_DELAY_DAYS * DAY               # only labels older than the delay
        for w in TERMINAL_WINDOWS:
            m = (ttimes > cutoff - w * DAY) & (ttimes <= cutoff)
            n = m.sum()
            f[f"TERM_NB_TX_{w}D"] = float(n)
            f[f"TERM_RISK_{w}D"] = tlabels[m].sum() / n if n > 0 else 0.0
        return f

    def add(self, tx_id: int, customer_id: int, terminal_id: int, amount: float, t: int):
        c = self.customers[customer_id]
        c.append((t, amount))
        while c and c[0][0] <= t - MAX_CUST_WINDOW:
            c.popleft()
        term = self.terminals[terminal_id]
        term.append((t, tx_id))
        while term and term[0][0] <= t - MAX_TERM_WINDOW:
            self.labels.pop(term[0][1], None)
            term.popleft()

    def add_label(self, tx_id: int, is_fraud: int):
        self.labels[tx_id] = int(is_fraud)


class FraudScorer:
    """Feature store + model + decision threshold = one call per transaction."""

    def __init__(self, model=None, threshold: float = 0.5):
        self.store = FeatureStore()
        self.model = model
        self.threshold = threshold

    def score(self, tx_id: int, customer_id: int, terminal_id: int, amount: float,
              ts: pd.Timestamp, t: int, explain: bool = False) -> dict:
        f = self.store.features(customer_id, terminal_id, amount, ts, t)
        self.store.add(tx_id, customer_id, terminal_id, amount, t)
        x = np.array([[f[c] for c in FEATURES]])
        p = float(self.model.predict(x)[0])
        out = {"transaction_id": tx_id, "fraud_probability": round(p, 4),
               "decision": "REVIEW" if p >= self.threshold else "APPROVE"}
        if explain:   # per-feature SHAP contributions, built into LightGBM
            contrib = self.model.predict(x, pred_contrib=True)[0][:-1]
            top = np.argsort(-contrib)[:3]
            out["top_reasons"] = [{"feature": FEATURES[i], "value": round(float(x[0, i]), 3),
                                   "impact": round(float(contrib[i]), 3)} for i in top if contrib[i] > 0]
        return out


def load_scorer() -> FraudScorer:
    """Load the saved model (plain-text LightGBM format, no pickle) and its threshold."""
    meta = json.loads((MODELS / "threshold.json").read_text())
    assert meta["features"] == FEATURES, "model was trained on a different feature list"
    return FraudScorer(lgb.Booster(model_file=str(MODELS / "lgbm_model.txt")), meta["threshold"])


def warm_up(scorer: FraudScorer, history: pd.DataFrame):
    """Load past transactions (and their known labels) into the feature store."""
    for r in history.itertuples(index=False):
        scorer.store.add(r.TRANSACTION_ID, r.CUSTOMER_ID, r.TERMINAL_ID, r.TX_AMOUNT, r.TX_TIME_SECONDS)
        scorer.store.add_label(r.TRANSACTION_ID, r.TX_FRAUD)
