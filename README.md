# 💳 Real-time Card Fraud Detection: from model to live scoring API

![tests](https://github.com/akashrupnar/fraud-detection/actions/workflows/tests.yml/badge.svg)

A fraud detection system built the way banks run it: **features computed from each card's and terminal's recent history, a decision threshold chosen by money, honest time-based evaluation, and a REST API that scores each transaction in under a millisecond.**

## Headline results (4-week test period, never seen in training or tuning)

| | Legacy rule (amount > $200) | **LightGBM model** |
|---|---|---|
| Total cost to the bank (missed fraud + $5 per alert reviewed) | $118.9K | **$47.0K (−60%)** |
| Fraud money caught (of $320.5K) | $206.4K (64%) | **$290.6K (91%)** |
| PR-AUC (ranking quality on 0.86% fraud) | 0.14 | **0.78** |
| Card Precision@100 (share of the 100 daily top-risk cards that are truly compromised) | 0.18 | **0.60** |
| Hacked-terminal fraud caught | **0%** | **71%** |
| Scoring latency per transaction (p50 / p99) | – | **0.26 ms / 0.42 ms** |

![Recall by fraud type](reports/figures/03_recall_by_fraud_type.png)

---

## 1. The problem
A bank sees thousands of card payments per hour, and about 1 in 120 is fraud. It must decide **instantly** whether to approve each payment or send it for review. Missing fraud loses money; every alert costs analyst time and annoys a real customer. A simple "flag anything over $200" rule catches obvious fraud but is blind to quieter patterns, such as a hacked shop terminal or stolen card details used for normal-looking amounts.

## 2. Data
Real transaction data is confidential, so this project generates **1.85M transactions over 6 months** (5,000 customers, 10,000 terminals) with [`src/simulate.py`](src/simulate.py). It follows the design of the simulator in the *Reproducible Machine Learning for Credit Card Fraud Detection* handbook by the ULB Machine Learning Group, the team behind the well-known Kaggle credit-card fraud dataset. Three fraud patterns, from easy to hard:

| Scenario | Pattern | What's needed to catch it |
|---|---|---|
| 1 | Any transaction above $220 | A simple rule works |
| 2 | **Hacked terminals:** every payment on 2 new terminals per day is fraud for 28 days | Terminal-history features |
| 3 | **Stolen card details:** 1/3 of a leaked card's payments for 14 days are fraud at 5× its usual amount | Customer-history features |

Overall fraud rate: **0.83%** (15,256 frauds).

## 3. Features: built for real time, without leakage
[`src/features.py`](src/features.py) creates 17 features:
- **Customer behaviour** (last 1/7/30 days): number of payments, average amount, and *this amount ÷ the card's 30-day average*
- **Terminal risk** (last 1/7/30 days): payment count and **fraud rate using only labels more than 7 days old**. In reality fraud is confirmed late (chargebacks, complaints), so using fresher labels would leak the future.
- **Time:** hour, night, weekend

The same features are computed **one transaction at a time** in [`src/online.py`](src/online.py) from an in-memory feature store. A unit test proves the batch and streaming versions agree to 1e-9, so there's **no training/serving skew**, a common cause of production ML failures.

## 4. Modelling and evaluation
- **Time-based split, never random:** train May–Jul → 7-day gap → validation (2 weeks) → 7-day gap → **test (4 weeks)**. The gaps mimic the delay before labels are known.
- **Models:** the legacy rule, Logistic Regression, and LightGBM (early-stopped on validation PR-AUC).
- **Metrics suited to imbalance:** PR-AUC instead of accuracy (predicting "never fraud" is 99.1% accurate and useless), plus **Card Precision@100**, the operational metric for a fraud team that can check 100 cards per day.
- **Threshold chosen by money:** on the validation weeks, the threshold minimises *missed fraud $ + $5 × alerts*. It's then applied unchanged to the test weeks.

| Method | PR-AUC | ROC-AUC | Card Prec@100 | Frauds caught | Alert precision | Alerts/day | **Total cost** |
|---|---|---|---|---|---|---|---|
| Rule: amount > $200 | 0.143 | 0.615 | 0.178 | 23.0% | 59.3% | 34 | $118.9K |
| Logistic Regression | 0.689 | 0.898 | 0.567 | 76.2% | 42.8% | 154 | $59.0K |
| **LightGBM** | **0.775** | **0.906** | **0.604** | **77.9%** | **55.3%** | 122 | **$47.0K** |

<p float="left">
  <img src="reports/figures/02_precision_recall.png" width="48%"/>
  <img src="reports/figures/06_cost_by_method.png" width="50%"/>
</p>
<p float="left">
  <img src="reports/figures/04_cost_vs_threshold.png" width="52%"/>
  <img src="reports/figures/05_feature_importance_shap.png" width="46%"/>
</p>

**Why fewer than 80% of fraud *transactions* are caught but 91% of fraud *money* is:** the threshold is cost-driven, so the model prioritises large frauds and lets through some small ones that would cost more to review than they're worth.

## 5. Real-time scoring
**Live replay** ([`src/replay.py`](src/replay.py)): the 283,114 test transactions are streamed one at a time through the feature store and model, after warming up with 37 days of history.
- Latency **0.26 ms median, 0.42 ms p99**, about **3,700 transactions/second** on one laptop CPU core
- Streaming scores equal the batch scores exactly (max difference 0.0)
- Alert volume averages **~108 cards/day** against a team capacity of 100 (over capacity on 21 of 28 days). Next step: a capacity-aware threshold that caps alerts at the team's daily limit.

<img src="reports/figures/07_daily_alerts.png" width="80%"/>

**REST API** ([`api/main.py`](api/main.py), FastAPI):
```bash
uvicorn api.main:app --reload        # then open http://127.0.0.1:8000/docs
```
```json
POST /score
{"transaction_id": 9000001, "customer_id": 2025, "terminal_id": 4120,
 "amount": 480.0, "timestamp": "2018-08-29T14:05:00"}

→ {"fraud_probability": 0.9934, "decision": "REVIEW",
   "top_reasons": [{"feature": "AMOUNT_VS_CUST_AVG_30D", "value": 3.138, "impact": 5.126},
                   {"feature": "TX_AMOUNT", "value": 480.0, "impact": 2.935}, ...],
   "latency_ms": 2.46}
```
Each decision comes with its **top reasons** (per-transaction SHAP values from LightGBM), so analysts can see *why* a payment was flagged. `POST /feedback` records confirmed labels. Input is validated (e.g. negative IDs → HTTP 422). The model is saved in LightGBM's **plain-text format rather than pickle**, so loading it can't execute code.

## 6. Engineering
- **9 unit tests** ([`tests/`](tests/test_pipeline.py)): simulator sanity, window maths, the label-delay leakage guard, **online/offline parity**, cost and Card Precision@k accounting, and API scoring and validation. They run on **GitHub Actions** on every push.
- **Dockerfile** for the API: `docker build -t fraud-api . && docker run -p 8000:8000 fraud-api`

## 7. How to run
```bash
pip install -r requirements.txt
python src/simulate.py     # 1.85M transactions (~5 s)
python src/features.py     # rolling features (~30 s)
python src/train.py        # models, threshold, charts (~1 min)
python src/replay.py       # live-stream replay (~1 min)
python -m pytest -q tests  # 9 tests
uvicorn api.main:app --reload
```

```
├── src/
│   ├── config.py      splits, windows, business costs
│   ├── simulate.py    transaction + fraud simulator
│   ├── features.py    batch features (training)
│   ├── online.py      streaming feature store + scorer (production)
│   ├── train.py       rule vs LR vs LightGBM, cost-based threshold, charts
│   └── replay.py      4-week live replay: latency, parity, alert volume
├── api/main.py        FastAPI service
├── models/            trained model (text format) + threshold
├── tests/             pytest suite (runs in CI)
├── Dockerfile
└── reports/           metrics.json, replay.json, figures
```

## 8. Limitations & next steps
- **Simulated data:** patterns are realistic but simpler than real fraud. The pipeline is designed to work on real transaction logs with the same columns.
- The feature store is in memory; production would use Redis or a streaming platform (Kafka/Flink) to share state across servers.
- Next: a capacity-aware threshold (top-100 cards/day), drift monitoring on feature distributions, and periodic retraining as fraud patterns change.

**Stack:** Python · pandas · LightGBM · scikit-learn · FastAPI · pytest · Docker · GitHub Actions
