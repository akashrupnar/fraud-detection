"""Step 2 — Offline (batch) feature engineering.

Raw transactions only say who paid, where, when and how much. Fraud shows up in how a
transaction compares with *history*, so we build two families of rolling-window features:

  Customer behaviour  (windows 1, 7, 30 days, including the current transaction)
      how many transactions the card made, and its average amount
      -> a sudden burst or an amount far above the card's normal = suspicious

  Terminal risk       (windows 1, 7, 30 days, shifted back by a 7-day label delay)
      how many transactions the terminal processed, and what share were confirmed fraud
      -> uses ONLY labels older than 7 days, because in reality fraud is confirmed late
         (customer complaints, chargebacks). Using fresher labels would be leakage.

The same features are computed one transaction at a time in src/online.py for real-time
scoring; tests/test_pipeline.py checks both give identical numbers (no training/serving skew).
"""
import numpy as np
import pandas as pd

from config import CUSTOMER_WINDOWS, LABEL_DELAY_DAYS, TERMINAL_WINDOWS

FEATURES = (
    ["TX_AMOUNT", "TX_HOUR", "TX_DURING_WEEKEND", "TX_DURING_NIGHT"]
    + [f"CUST_NB_TX_{w}D" for w in CUSTOMER_WINDOWS]
    + [f"CUST_AVG_AMOUNT_{w}D" for w in CUSTOMER_WINDOWS]
    + ["AMOUNT_VS_CUST_AVG_30D"]
    + [f"TERM_NB_TX_{w}D" for w in TERMINAL_WINDOWS]
    + [f"TERM_RISK_{w}D" for w in TERMINAL_WINDOWS]
)


def time_features(dt: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "TX_HOUR": dt.dt.hour.astype(np.int8),
        "TX_DURING_WEEKEND": (dt.dt.weekday >= 5).astype(np.int8),
        "TX_DURING_NIGHT": (dt.dt.hour < 6).astype(np.int8),
    }, index=dt.index)


def _rolling(tx: pd.DataFrame, key: str, col: str, days: int, how: str) -> pd.Series:
    """Rolling sum/count/mean of `col` over the window (t - days, t] per `key`."""
    g = (tx[[key, "TX_DATETIME", col]].sort_values([key, "TX_DATETIME"], kind="stable")
         .set_index("TX_DATETIME").groupby(key)[col].rolling(f"{days}D"))
    out = getattr(g, how)().reset_index(level=0, drop=True)
    order = tx.sort_values([key, "TX_DATETIME"], kind="stable").index
    return pd.Series(out.to_numpy(), index=order).reindex(tx.index)


def customer_features(tx: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for w in CUSTOMER_WINDOWS:
        n = _rolling(tx, "CUSTOMER_ID", "TX_AMOUNT", w, "count")
        s = _rolling(tx, "CUSTOMER_ID", "TX_AMOUNT", w, "sum")
        out[f"CUST_NB_TX_{w}D"] = n
        out[f"CUST_AVG_AMOUNT_{w}D"] = s / n
    df = pd.DataFrame(out)
    avg = df["CUST_AVG_AMOUNT_30D"]
    df["AMOUNT_VS_CUST_AVG_30D"] = np.where(avg > 0, tx["TX_AMOUNT"] / avg.where(avg > 0, 1), 1.0)
    return df


def terminal_features(tx: pd.DataFrame) -> pd.DataFrame:
    """Counts and fraud rate in (t - delay - w, t - delay]: windowed totals minus the
    most recent `delay` days, whose labels are not yet known."""
    d = LABEL_DELAY_DAYS
    n_d = _rolling(tx, "TERMINAL_ID", "TX_FRAUD", d, "count")
    f_d = _rolling(tx, "TERMINAL_ID", "TX_FRAUD", d, "sum")
    out = {}
    for w in TERMINAL_WINDOWS:
        n = _rolling(tx, "TERMINAL_ID", "TX_FRAUD", d + w, "count") - n_d
        f = _rolling(tx, "TERMINAL_ID", "TX_FRAUD", d + w, "sum") - f_d
        out[f"TERM_NB_TX_{w}D"] = n
        out[f"TERM_RISK_{w}D"] = np.where(n > 0, f / n.where(n > 0, 1), 0.0)
    return pd.DataFrame(out)


def build_features(tx: pd.DataFrame) -> pd.DataFrame:
    tx = tx.reset_index(drop=True)
    feats = pd.concat([tx[["TX_AMOUNT"]], time_features(tx["TX_DATETIME"]),
                       customer_features(tx), terminal_features(tx)], axis=1)
    return pd.concat([tx, feats.drop(columns="TX_AMOUNT")], axis=1)


if __name__ == "__main__":
    import time
    from config import DATA
    t0 = time.time()
    df = build_features(pd.read_parquet(DATA / "transactions.parquet"))
    df.to_parquet(DATA / "features.parquet", index=False)
    print(f"Built {len(FEATURES)} features for {len(df):,} transactions in {time.time()-t0:.0f}s")
    print(df[FEATURES].describe().T[["mean", "min", "max"]].round(3).to_string())
