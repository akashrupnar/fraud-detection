"""Step 3 — Train fraud models, pick a money-based alert threshold, evaluate on the future.

Splits are by TIME, never random (random splits leak the future into training):
    train  May-Jul  |  7-day gap  |  validation 2 weeks  |  7-day gap  |  test 4 weeks
The gaps reflect that fraud labels arrive ~1 week late in reality.

Compared methods:
    * Rule: flag any transaction above $200 (a typical legacy bank rule)
    * Logistic Regression (scaled features)
    * LightGBM (gradient-boosted trees)

Metrics:
    * PR-AUC (average precision): ranking quality on very imbalanced data (ROC-AUC flatters)
    * Card Precision@100: each day the fraud team can check 100 cards; what share are
      actually compromised?  (an operational metric used in industry)
    * $ cost = fraud money not caught + $5 review cost per alert, at a threshold chosen
      on the validation period to minimise that cost

Run:  python src/train.py           (~1-2 min)
Output: models/lgbm_model.txt, models/threshold.json, reports/metrics.json, figures
"""
import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import ANALYST_CAPACITY, DATA, MODELS, REPORTS, REVIEW_COST, RULE_AMOUNT, SEED, TEST, TRAIN, VALID
from features import FEATURES
from style import BLUE, GRAY, MODEL_COLORS, ORANGE, TEXT, apply_style, save

LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  metric="average_precision", seed=SEED, verbose=-1)


def period(df, start_end):
    s, e = start_end
    return df[(df.TX_DATETIME >= s) & (df.TX_DATETIME < pd.Timestamp(e) + pd.Timedelta(days=1))]


def card_precision_at_k(df: pd.DataFrame, score: np.ndarray, k: int = ANALYST_CAPACITY) -> float:
    """Each day, rank cards by their highest score; share of the top-k with real fraud."""
    d = df.assign(score=score).groupby(["TX_DAY", "CUSTOMER_ID"]).agg(
        score=("score", "max"), fraud=("TX_FRAUD", "max")).reset_index()
    top = d.sort_values("score", ascending=False).groupby("TX_DAY").head(k)
    return float(top.groupby("TX_DAY")["fraud"].mean().mean())


def cost_at(df: pd.DataFrame, alert: np.ndarray) -> dict:
    fraud = df.TX_FRAUD.to_numpy() == 1
    amt = df.TX_AMOUNT.to_numpy()
    missed = amt[fraud & ~alert].sum()
    caught = amt[fraud & alert].sum()
    n_alerts = int(alert.sum())
    return {"fraud_amount_total": float(amt[fraud].sum()), "fraud_amount_caught": float(caught),
            "fraud_amount_missed": float(missed), "alerts": n_alerts,
            "alerts_per_day": n_alerts / df.TX_DAY.nunique(),
            "review_cost": n_alerts * REVIEW_COST, "total_cost": float(missed + n_alerts * REVIEW_COST),
            "fraud_tx_recall": float(alert[fraud].mean()), "alert_precision": float(fraud[alert].mean()) if n_alerts else 0.0}


def best_threshold(df, proba):
    grid = np.unique(np.quantile(proba, np.linspace(0.9, 0.9999, 400)))
    costs = [cost_at(df, proba >= t)["total_cost"] for t in grid]
    return float(grid[int(np.argmin(costs))]), grid, np.array(costs)


def main():
    apply_style()
    df = pd.read_parquet(DATA / "features.parquet")
    tr, va, te = period(df, TRAIN), period(df, VALID), period(df, TEST)
    print(f"train {len(tr):,} ({tr.TX_FRAUD.mean():.2%} fraud) | valid {len(va):,} | test {len(te):,}")

    # ---------- models ----------
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(tr[FEATURES], tr.TX_FRAUD)
    dtr = lgb.Dataset(tr[FEATURES], tr.TX_FRAUD)
    dva = lgb.Dataset(va[FEATURES], va.TX_FRAUD, reference=dtr)
    gbm = lgb.train(LGB_PARAMS, dtr, 1000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(50, verbose=False)])
    print(f"LightGBM best iteration: {gbm.best_iteration}")

    scorers = {
        "Rule: amount > $200": lambda d: (d.TX_AMOUNT > RULE_AMOUNT).astype(float).to_numpy(),
        "Logistic Regression": lambda d: lr.predict_proba(d[FEATURES])[:, 1],
        "LightGBM": lambda d: gbm.predict(d[FEATURES], num_iteration=gbm.best_iteration),
    }

    results, curves, thresholds = {}, {}, {}
    for name, f in scorers.items():
        p_va, p_te = f(va), f(te)
        if name.startswith("Rule"):
            thr = 0.5                                   # the rule is already a yes/no decision
        else:
            thr, grid, costs = best_threshold(va, p_va)  # chosen on VALIDATION only
            if name == "LightGBM":
                curves["cost_grid"] = (grid, costs)
        thresholds[name] = thr
        r = {"test_pr_auc": average_precision_score(te.TX_FRAUD, p_te),
             "test_roc_auc": roc_auc_score(te.TX_FRAUD, p_te),
             "card_precision_at_100": card_precision_at_k(te, p_te),
             "threshold": thr, **cost_at(te, p_te >= thr)}
        r["recall_by_scenario"] = {int(s): float((p_te[te.TX_FRAUD_SCENARIO.to_numpy() == s] >= thr).mean())
                                   for s in (1, 2, 3)}
        results[name] = r
        curves[name] = precision_recall_curve(te.TX_FRAUD, p_te)

    table = pd.DataFrame(results).T[["test_pr_auc", "test_roc_auc", "card_precision_at_100", "fraud_tx_recall",
                                     "alert_precision", "alerts_per_day", "fraud_amount_caught", "total_cost"]]
    print("\n" + table.astype(float).round(3).to_string())

    no_model_cost = results["LightGBM"]["fraud_amount_total"]
    summary = {
        "test_period": TEST, "test_transactions": len(te), "test_frauds": int(te.TX_FRAUD.sum()),
        "cost_if_no_detection": no_model_cost,
        "saving_vs_rule_usd": results["Rule: amount > $200"]["total_cost"] - results["LightGBM"]["total_cost"],
        "saving_vs_rule_pct": 100 * (1 - results["LightGBM"]["total_cost"] / results["Rule: amount > $200"]["total_cost"]),
        "models": results, "lgbm_best_iteration": gbm.best_iteration,
        "assumptions": {"review_cost_per_alert": REVIEW_COST, "analyst_capacity_cards_per_day": ANALYST_CAPACITY},
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k.startswith(("saving", "cost", "test_"))}, indent=2, default=float))

    # ---------- save model (plain-text format, safe to load: no pickle) ----------
    MODELS.mkdir(exist_ok=True)
    gbm.save_model(str(MODELS / "lgbm_model.txt"), num_iteration=gbm.best_iteration)
    (MODELS / "threshold.json").write_text(json.dumps({"threshold": thresholds["LightGBM"], "features": FEATURES}))

    # ---------- figures ----------
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for name in ["Logistic Regression", "LightGBM"]:
        prec, rec, _ = curves[name]
        ax.plot(rec, prec, color=MODEL_COLORS[name], lw=2, label=f"{name} (PR-AUC {results[name]['test_pr_auc']:.2f})")
    rr = results["Rule: amount > $200"]
    ax.scatter([rr["fraud_tx_recall"]], [rr["alert_precision"]], s=80, color=GRAY, zorder=5,
               edgecolor="white", linewidth=2, label="Rule: amount > $200")
    ax.axhline(te.TX_FRAUD.mean(), color=GRAY, lw=1, ls="--")
    ax.text(0.02, te.TX_FRAUD.mean() + 0.015, "random guessing", ha="left", fontsize=8, color=GRAY)
    ax.set_xlabel("Recall (share of frauds caught)"); ax.set_ylabel("Precision (share of alerts that are fraud)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title("Precision vs recall on the 4-week test period")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), fontsize=8.5)
    save(fig, "02_precision_recall.png")

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels = {1: "Large amount\n(> $220)", 2: "Hacked\nterminal", 3: "Stolen card\ndetails"}
    x = np.arange(3); wdt = 0.26
    for i, name in enumerate(scorers):
        vals = [results[name]["recall_by_scenario"][s] * 100 for s in (1, 2, 3)]
        bars = ax.bar(x + (i - 1) * wdt, vals, wdt * 0.92, color=MODEL_COLORS[name], label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [labels[s] for s in (1, 2, 3)])
    ax.set_ylabel("% of frauds caught"); ax.set_ylim(0, 112)
    ax.set_title("Rules only catch the obvious fraud; ML catches the hidden kinds")
    ax.legend(loc="upper right", fontsize=8.5, ncols=3)
    save(fig, "03_recall_by_fraud_type.png")

    grid, costs = curves["cost_grid"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(grid, costs / 1000, color=BLUE, lw=2)
    t = thresholds["LightGBM"]
    ax.axvline(t, color=ORANGE, lw=1.5, ls="--")
    ax.text(t, costs.max() / 1000 * 0.9, f"  chosen threshold {t:.2f}", color=TEXT, fontsize=9)
    ax.set_xscale("logit")
    ax.set_xlabel("Alert threshold on fraud probability (logit scale)")
    ax.set_ylabel("Cost on validation ($ thousands)")
    ax.set_title("Choosing the alert threshold by money, not accuracy")
    save(fig, "04_cost_vs_threshold.png")

    contrib = gbm.predict(te[FEATURES].sample(20000, random_state=SEED), pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(0), index=FEATURES).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
    ax.set_xlabel("Mean |SHAP value| (impact on fraud score, log-odds)")
    ax.set_title("What drives the fraud score")
    save(fig, "05_feature_importance_shap.png")

    names = list(scorers)
    caught = [results[n]["fraud_amount_caught"] / 1000 for n in names]
    missed = [results[n]["fraud_amount_missed"] / 1000 for n in names]
    review = [results[n]["review_cost"] / 1000 for n in names]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(names, missed, color=ORANGE, height=0.5, label="Fraud money lost (missed)")
    ax.barh(names, review, left=missed, color=BLUE, height=0.5, label="Alert review cost ($5 each)",
            edgecolor="white", linewidth=2)
    for i, n in enumerate(names):
        tot = missed[i] + review[i]
        ax.text(tot + 1, i, f"\\${tot:,.0f}K total", va="center", fontsize=9, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, max(m + r for m, r in zip(missed, review)) * 1.25)
    ax.set_xlabel("Cost over the 4 test weeks ($ thousands)")
    ax.set_title("What fraud costs the bank under each approach")
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, "06_cost_by_method.png")
    print("Saved model, metrics and figures")


if __name__ == "__main__":
    main()
