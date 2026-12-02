"""Step 4 — Replay the 4-week test period as a live stream, one transaction at a time.

This is what production looks like: each transaction arrives, its features are computed
from the in-memory history, it is scored and approved or sent for review, all before the
next one arrives. Confirmed fraud labels feed back in and are used after the 7-day delay.

Checks:
  * latency per transaction (p50 / p99) and throughput
  * the streaming scores equal the batch scores from training (no training/serving skew)
  * daily alert volume vs the fraud team's capacity

Run:  python src/replay.py          (~1-2 min)
Output: reports/replay.json, reports/figures/07_daily_alerts.png
"""
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ANALYST_CAPACITY, DATA, LABEL_DELAY_DAYS, REPORTS, TERMINAL_WINDOWS, TEST
from features import FEATURES
from online import load_scorer, warm_up
from style import BLUE, GRAY, ORANGE, TEXT, apply_style, save
from train import period


def main():
    apply_style()
    tx = pd.read_parquet(DATA / "transactions.parquet")
    start = pd.Timestamp(TEST[0])
    history = tx[(tx.TX_DATETIME < start) &
                 (tx.TX_DATETIME >= start - pd.Timedelta(days=LABEL_DELAY_DAYS + max(TERMINAL_WINDOWS)))]
    stream = period(tx, TEST)

    scorer = load_scorer()
    warm_up(scorer, history)
    print(f"warmed feature store with {len(history):,} past transactions; streaming {len(stream):,}")

    probs, lat = np.empty(len(stream)), np.empty(len(stream))
    t_start = time.perf_counter()
    for i, r in enumerate(stream.itertuples(index=False)):
        t0 = time.perf_counter()
        out = scorer.score(r.TRANSACTION_ID, r.CUSTOMER_ID, r.TERMINAL_ID, r.TX_AMOUNT,
                           r.TX_DATETIME, r.TX_TIME_SECONDS)
        lat[i] = (time.perf_counter() - t0) * 1000
        probs[i] = out["fraud_probability"]
        # the confirmed label is stored now but only used by features after the 7-day delay
        scorer.store.add_label(r.TRANSACTION_ID, r.TX_FRAUD)
    wall = time.perf_counter() - t_start

    # parity: streaming scores vs batch scores of the same model on offline features
    feats = pd.read_parquet(DATA / "features.parquet").set_index("TRANSACTION_ID").loc[stream.TRANSACTION_ID]
    batch = scorer.model.predict(feats[FEATURES].to_numpy())
    max_diff = float(np.abs(np.round(batch, 4) - probs).max())

    alerts = probs >= scorer.threshold
    flagged = stream.assign(alert=alerts, date=stream.TX_DATETIME.dt.date)
    daily = flagged.groupby("date").agg(alerts=("alert", "sum"))
    daily["cards_flagged"] = flagged[flagged.alert].groupby("date")["CUSTOMER_ID"].nunique()
    daily = daily.fillna(0)

    res = {
        "transactions_streamed": int(len(stream)),
        "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p99": float(np.percentile(lat, 99)),
        "throughput_tx_per_sec": float(len(stream) / wall),
        "max_abs_diff_stream_vs_batch": max_diff,
        "alerts_per_day_avg": float(daily.alerts.mean()),
        "cards_flagged_per_day_avg": float(daily.cards_flagged.mean()),
        "days_over_capacity": int((daily.cards_flagged > ANALYST_CAPACITY).sum()),
    }
    (REPORTS / "replay.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = pd.to_datetime(daily.index)
    ax.bar(x, daily.cards_flagged, color=BLUE, width=0.75, label="Cards flagged for review")
    ax.axhline(ANALYST_CAPACITY, color=ORANGE, lw=1.5, ls="--")
    ax.text(x[0], ANALYST_CAPACITY + 3, f"Fraud team capacity: {ANALYST_CAPACITY} cards/day",
            color=TEXT, fontsize=9)
    ax.set_ylabel("Cards per day")
    ax.set_ylim(0, max(daily.cards_flagged.max(), ANALYST_CAPACITY) * 1.25)
    ax.set_title(f"Live replay: ~{res['cards_flagged_per_day_avg']:.0f} cards flagged per day "
                 f"vs a team capacity of {ANALYST_CAPACITY}")
    fig.autofmt_xdate()
    save(fig, "07_daily_alerts.png")


if __name__ == "__main__":
    main()
