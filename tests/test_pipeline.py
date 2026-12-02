"""Unit tests — run with `pytest -q`. They generate their own small data, so they run on CI
without the full dataset."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import START_DATE                       # noqa: E402
from features import FEATURES, build_features       # noqa: E402
from online import FeatureStore, seconds_since_start  # noqa: E402
from simulate import simulate                       # noqa: E402
from train import card_precision_at_k, cost_at      # noqa: E402


@pytest.fixture(scope="module")
def sim():
    return simulate(seed=7)


def make_tx(rows):
    """rows: (customer, terminal, day_float, amount, fraud)"""
    df = pd.DataFrame(rows, columns=["CUSTOMER_ID", "TERMINAL_ID", "day", "TX_AMOUNT", "TX_FRAUD"])
    df["TX_TIME_SECONDS"] = (df["day"] * 86400).astype(int)
    df["TX_DATETIME"] = pd.Timestamp(START_DATE) + pd.to_timedelta(df["TX_TIME_SECONDS"], unit="s")
    df["TRANSACTION_ID"] = np.arange(len(df))
    return df.sort_values("TX_TIME_SECONDS").reset_index(drop=True)


# ---------- simulator ----------
def test_simulation_is_realistic(sim):
    assert 0.005 < sim.TX_FRAUD.mean() < 0.012                    # ~0.8% fraud
    assert set(sim.TX_FRAUD_SCENARIO.unique()) == {0, 1, 2, 3}
    assert (sim.TX_AMOUNT >= 0).all()
    assert sim.TX_TIME_SECONDS.is_monotonic_increasing


def test_simulation_is_reproducible():
    a, b = simulate(seed=1), simulate(seed=1)
    pd.testing.assert_frame_equal(a.head(1000), b.head(1000))


# ---------- features ----------
def test_customer_window_counts():
    df = build_features(make_tx([(0, 0, 0.1, 10, 0), (0, 0, 0.5, 30, 0), (0, 0, 2.0, 50, 0)]))
    assert df["CUST_NB_TX_1D"].tolist() == [1, 2, 1]               # 3rd tx: earlier ones >1 day ago
    assert df["CUST_NB_TX_7D"].tolist() == [1, 2, 3]
    assert df.loc[2, "CUST_AVG_AMOUNT_7D"] == pytest.approx(30.0)


def test_terminal_risk_ignores_recent_labels():
    """A fraud 3 days ago is not yet 'known' (7-day delay); one 8 days ago is."""
    recent = build_features(make_tx([(1, 5, 0.0, 10, 1), (2, 5, 3.0, 10, 0)]))
    assert recent.loc[1, "TERM_RISK_30D"] == 0.0
    old = build_features(make_tx([(1, 5, 0.0, 10, 1), (2, 5, 8.0, 10, 0)]))
    assert old.loc[1, "TERM_RISK_30D"] == 1.0
    assert old.loc[1, "TERM_NB_TX_30D"] == 1


def test_online_features_match_offline(sim):
    """Training/serving skew check: one-at-a-time features == batch features."""
    sub = sim[(sim.CUSTOMER_ID < 300) & (sim.TX_DAY < 45)].reset_index(drop=True)
    offline = build_features(sub).set_index("TRANSACTION_ID")
    store = FeatureStore()
    rows = []
    for r in sub.itertuples(index=False):
        f = store.features(r.CUSTOMER_ID, r.TERMINAL_ID, r.TX_AMOUNT, r.TX_DATETIME, r.TX_TIME_SECONDS)
        store.add(r.TRANSACTION_ID, r.CUSTOMER_ID, r.TERMINAL_ID, r.TX_AMOUNT, r.TX_TIME_SECONDS)
        store.add_label(r.TRANSACTION_ID, r.TX_FRAUD)
        rows.append({**f, "TRANSACTION_ID": r.TRANSACTION_ID})
    online = pd.DataFrame(rows).set_index("TRANSACTION_ID")
    np.testing.assert_allclose(online[FEATURES].to_numpy(), offline.loc[online.index, FEATURES].to_numpy(),
                               rtol=0, atol=1e-9)


def test_seconds_since_start():
    assert seconds_since_start(pd.Timestamp(START_DATE) + pd.Timedelta(days=2)) == 2 * 86400


# ---------- business metrics ----------
def test_cost_accounting():
    df = pd.DataFrame({"TX_FRAUD": [1, 1, 0, 0], "TX_AMOUNT": [100.0, 40.0, 10.0, 10.0], "TX_DAY": [0, 0, 0, 1]})
    r = cost_at(df, np.array([True, False, True, False]))
    assert r["fraud_amount_missed"] == 40.0
    assert r["alerts"] == 2 and r["review_cost"] == 10.0
    assert r["total_cost"] == 50.0


def test_card_precision_at_k():
    df = pd.DataFrame({"TX_DAY": [0, 0, 0], "CUSTOMER_ID": [1, 2, 3], "TX_FRAUD": [1, 0, 1]})
    assert card_precision_at_k(df, np.array([0.9, 0.8, 0.1]), k=2) == 0.5


# ---------- API ----------
@pytest.mark.skipif(not (ROOT / "models" / "lgbm_model.txt").exists(), reason="needs a trained model")
def test_api_scores_and_validates():
    from fastapi.testclient import TestClient
    sys.path.insert(0, str(ROOT))
    from api.main import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    big = c.post("/score", json={"transaction_id": 1, "customer_id": 10, "terminal_id": 3,
                                 "amount": 900.0, "timestamp": "2018-08-29T12:00:00"}).json()
    assert big["decision"] == "REVIEW" and 0 <= big["fraud_probability"] <= 1
    assert c.post("/score", json={"transaction_id": 2, "customer_id": -5, "terminal_id": 3,
                                  "amount": 9.0, "timestamp": "2018-08-29T12:00:00"}).status_code == 422
