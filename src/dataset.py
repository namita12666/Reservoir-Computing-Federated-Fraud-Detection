"""Synthetic transaction generation and fraud injection."""

import numpy as np
import pandas as pd

def generate_profiles(cfg, rng):
    n, m = cfg["n_customers"], cfg["n_terminals"]
    cust = pd.DataFrame({"customer_id": np.arange(n),
                         "x": rng.uniform(0, 100, n), "y": rng.uniform(0, 100, n),
                         "mean_amount": rng.uniform(5, 100, n)})
    cust["std_amount"] = cust.mean_amount / 2
    cust["tx_per_day"] = rng.uniform(0, 4, n)
    term = pd.DataFrame({"terminal_id": np.arange(m),
                         "x": rng.uniform(0, 100, m), "y": rng.uniform(0, 100, m)})
    return cust, term

def generate_transactions(cust, term, cfg, rng):
    txy = term[["x", "y"]].values
    parts = []
    for r in cust.itertuples():
        avail = np.flatnonzero(((txy - [r.x, r.y]) ** 2).sum(1) < cfg["radius"] ** 2)
        if len(avail) == 0:
            continue
        n_tx = rng.poisson(r.tx_per_day, cfg["n_days"])
        if n_tx.sum() == 0:
            continue
        day = np.repeat(np.arange(cfg["n_days"]), n_tx)
        sec = rng.normal(43200, 20000, len(day)).astype(int)
        ok = (sec > 0) & (sec < 86400)
        day, sec = day[ok], sec[ok]
        amt = rng.normal(r.mean_amount, r.std_amount, len(day))
        neg = amt < 0
        amt[neg] = rng.uniform(0, 2 * r.mean_amount, neg.sum())
        parts.append(pd.DataFrame({"customer_id": r.customer_id, "terminal_id": rng.choice(avail, len(day)),
                                   "day": day, "t_sec": day * 86400 + sec, "amount": np.round(amt, 2)}))
    tx = pd.concat(parts, ignore_index=True)
    return tx

def add_fraud_scenarios(tx, cfg, rng):
    n_days = cfg["n_days"]
    amount = tx["amount"].values.copy()
    day, cid, tid = tx["day"].values, tx["customer_id"].values, tx["terminal_id"].values
    scen = np.zeros(len(tx), dtype=np.int8)
    # Scenario 1
    scen[amount > 220] |= 1
    # Scenario 2
    for d in range(n_days):
        comp = rng.choice(cfg["n_terminals"], 2, replace=False)
        scen[(day >= d) & (day < d + 28) & np.isin(tid, comp)] |= 2
    # Scenario 3
    for d in range(n_days):
        comp = rng.choice(cfg["n_customers"], 3, replace=False)
        idx = np.flatnonzero((day >= d) & (day < d + 14) & np.isin(cid, comp))
        if len(idx) >= 3:
            pick = rng.choice(idx, len(idx) // 3, replace=False)
            amount[pick] = amount[pick] * 5
            scen[pick] |= 4
    tx = tx.copy()
    tx["amount"], tx["scenario"] = amount, scen
    tx["is_fraud"] = (scen > 0).astype(np.int8)
    return tx
