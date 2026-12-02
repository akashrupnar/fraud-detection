"""Step 1 — Generate 6 months of card transactions with realistic fraud.

Real bank transaction data is confidential, so research groups publish simulators. This
follows the design of the transaction simulator in the "Reproducible Machine Learning for
Credit Card Fraud Detection" handbook (Le Borgne et al., ULB Machine Learning Group, the
team behind the well-known Kaggle credit-card fraud dataset):

  * 5,000 customers and 10,000 payment terminals placed on a map; each customer only
    shops at terminals near them, with their own typical spend and frequency.
  * Three fraud scenarios, from easy to hard:
      1. Any transaction above $220 is fraud              (a simple rule can catch this)
      2. Compromised terminals: each day 2 terminals are hacked and every transaction
         on them for the next 28 days is fraud           (needs terminal-history features)
      3. Compromised cards: each day 3 customers' card details leak; for 14 days a third
         of their transactions are fraud at 5x their usual amount
                                                         (needs customer-history features)

Run:  python src/simulate.py        (~20 seconds)
Output: data/transactions.parquet
"""
import time

import numpy as np
import pandas as pd

from config import DATA, N_CUSTOMERS, N_DAYS, N_TERMINALS, SEED, START_DATE, TERMINAL_RADIUS


def make_customers(rng):
    mean_amount = rng.uniform(5, 100, N_CUSTOMERS)
    return pd.DataFrame({
        "CUSTOMER_ID": np.arange(N_CUSTOMERS),
        "x": rng.uniform(0, 100, N_CUSTOMERS), "y": rng.uniform(0, 100, N_CUSTOMERS),
        "mean_amount": mean_amount, "std_amount": mean_amount / 2,
        "mean_tx_per_day": rng.uniform(0, 4, N_CUSTOMERS),
    })


def make_terminals(rng):
    return pd.DataFrame({"TERMINAL_ID": np.arange(N_TERMINALS),
                         "x": rng.uniform(0, 100, N_TERMINALS), "y": rng.uniform(0, 100, N_TERMINALS)})


def nearby_terminals(customers, terminals):
    """Ragged list of terminal ids within TERMINAL_RADIUS of each customer."""
    t_xy = terminals[["x", "y"]].to_numpy()
    lists = []
    for start in range(0, len(customers), 500):
        c_xy = customers[["x", "y"]].to_numpy()[start:start + 500]
        d2 = ((c_xy[:, None, :] - t_xy[None, :, :]) ** 2).sum(-1)
        lists += [np.flatnonzero(row < TERMINAL_RADIUS ** 2) for row in d2]
    return lists


def make_transactions(rng, customers, terminal_lists):
    counts = rng.poisson(customers["mean_tx_per_day"].to_numpy()[:, None], (N_CUSTOMERS, N_DAYS))
    cust = np.repeat(np.repeat(np.arange(N_CUSTOMERS), N_DAYS), counts.ravel())
    day = np.repeat(np.tile(np.arange(N_DAYS), N_CUSTOMERS), counts.ravel())

    # time of day: centred on noon; redraw anything outside the day
    secs = rng.normal(86400 / 2, 20000, len(cust))
    bad = (secs < 0) | (secs >= 86400)
    while bad.any():
        secs[bad] = rng.normal(86400 / 2, 20000, bad.sum())
        bad = (secs < 0) | (secs >= 86400)

    # amount: customer's usual spend; negative draws replaced by a uniform draw
    mu, sd = customers["mean_amount"].to_numpy()[cust], customers["std_amount"].to_numpy()[cust]
    amount = rng.normal(mu, sd)
    neg = amount < 0
    amount[neg] = rng.uniform(0, mu[neg] * 2)

    # terminal: uniformly among the customer's nearby terminals
    n_near = np.array([len(t) for t in terminal_lists])
    keep = n_near[cust] > 0
    cust, day, secs, amount = cust[keep], day[keep], secs[keep], amount[keep]
    offsets = np.concatenate([[0], np.cumsum(n_near)[:-1]])
    flat = np.concatenate(terminal_lists)
    pick = (rng.random(len(cust)) * n_near[cust]).astype(int)
    terminal = flat[offsets[cust] + pick]

    tx = pd.DataFrame({"CUSTOMER_ID": cust, "TERMINAL_ID": terminal, "TX_DAY": day,
                       "TX_TIME_SECONDS": day * 86400 + secs.astype(int),
                       "TX_AMOUNT": np.round(amount, 2)})
    tx["TX_DATETIME"] = pd.Timestamp(START_DATE) + pd.to_timedelta(tx["TX_TIME_SECONDS"], unit="s")
    return tx.sort_values("TX_TIME_SECONDS").reset_index(drop=True)


def add_fraud(rng, tx):
    tx["TX_FRAUD"] = 0
    tx["TX_FRAUD_SCENARIO"] = 0

    # Scenario 1: large amounts
    s1 = tx["TX_AMOUNT"] > 220
    tx.loc[s1, ["TX_FRAUD", "TX_FRAUD_SCENARIO"]] = [1, 1]

    # Scenario 2: 2 terminals compromised per day, for 28 days
    comp = pd.DataFrame({"TERMINAL_ID": rng.integers(0, N_TERMINALS, N_DAYS * 2),
                         "start": np.repeat(np.arange(N_DAYS), 2)})
    m = tx.reset_index().merge(comp, on="TERMINAL_ID")
    hit = m.loc[(m.TX_DAY >= m.start) & (m.TX_DAY < m.start + 28), "index"].unique()
    tx.loc[hit, ["TX_FRAUD", "TX_FRAUD_SCENARIO"]] = [1, 2]

    # Scenario 3: 3 cards compromised per day; for 14 days, 1/3 of their tx are 5x fraud
    comp = pd.DataFrame({"CUSTOMER_ID": rng.integers(0, tx.CUSTOMER_ID.max() + 1, N_DAYS * 3),
                         "start": np.repeat(np.arange(N_DAYS), 3)})
    m = tx.reset_index().merge(comp, on="CUSTOMER_ID")
    cand = m.loc[(m.TX_DAY >= m.start) & (m.TX_DAY < m.start + 14), "index"].unique()
    hit = cand[rng.random(len(cand)) < 1 / 3]
    tx.loc[hit, "TX_AMOUNT"] = (tx.loc[hit, "TX_AMOUNT"] * 5).round(2)
    tx.loc[hit, ["TX_FRAUD", "TX_FRAUD_SCENARIO"]] = [1, 3]
    return tx


def simulate(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    customers, terminals = make_customers(rng), make_terminals(rng)
    tx = make_transactions(rng, customers, nearby_terminals(customers, terminals))
    tx = add_fraud(rng, tx)
    tx.insert(0, "TRANSACTION_ID", np.arange(len(tx)))
    return tx[["TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT",
               "TX_TIME_SECONDS", "TX_DAY", "TX_FRAUD", "TX_FRAUD_SCENARIO"]]


if __name__ == "__main__":
    t0 = time.time()
    DATA.mkdir(exist_ok=True)
    tx = simulate()
    tx.to_parquet(DATA / "transactions.parquet", index=False)
    print(f"{len(tx):,} transactions | {tx.TX_FRAUD.sum():,} frauds ({tx.TX_FRAUD.mean():.2%}) | "
          f"{time.time()-t0:.0f}s")
    print(tx.groupby("TX_FRAUD_SCENARIO").size().rename("count").to_string())
