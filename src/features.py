"""Causal transaction features, training-only scaling and score smoothing."""

import numpy as np
import pandas as pd

BASE_FEATURES = ["log_amount", "log_ratio_to_mean", "hour_sin", "hour_cos", "log_dt", "new_terminal"]
RICH_FEATURES = ["z_amount", "log_cnt_1d", "log_cnt_7d", "log_ratio_mean7", "log_ratio_mean30", "velocity"]

def prepare(tx, cfg, rich=None):
    """rich=True adds 6 causal customer-relative features (rolling 1/7/30-day windows, z-score vs own history)."""
    rich = cfg["use_rich_features"] if rich is None else rich
    tx = tx.sort_values(["customer_id", "t_sec"], kind="stable").reset_index(drop=True)
    g = tx.groupby("customer_id")
    pos = g.cumcount().values
    amt = tx.amount.values
    dt = (tx.t_sec - g["t_sec"].shift(1)).fillna(86400.0).values
    sum_prev = g["amount"].cumsum().values - amt
    mean_prev = np.where(pos > 0, sum_prev / np.maximum(pos, 1), amt)
    new_term = (tx.groupby(["customer_id", "terminal_id"]).cumcount() == 0).astype(float).values
    ang = 2 * np.pi * (tx.t_sec.values % 86400) / 86400
    cols = {"log_amount": np.log1p(amt), "log_ratio_to_mean": np.log1p(amt) - np.log1p(mean_prev),
            "hour_sin": np.sin(ang), "hour_cos": np.cos(ang), "log_dt": np.log1p(dt), "new_terminal": new_term}
    if rich:
        sq_prev = (pd.Series(amt ** 2).groupby(tx.customer_id.values).cumsum().values) - amt ** 2
        var_prev = np.maximum(sq_prev / np.maximum(pos, 1) - mean_prev ** 2, 0)
        denom = np.maximum(np.sqrt(var_prev), 0.3 * mean_prev + 1.0)
        cols["z_amount"] = np.where(pos > 0, np.clip((amt - mean_prev) / denom, -10, 10), 0.0)
        key = tx.customer_id.values.astype(np.int64) * 10 ** 9 + tx.t_sec.values      # sorted ascending
        cs = np.concatenate([[0.0], np.cumsum(amt)]); i = np.arange(len(tx))
        def window(sec):
            st = np.searchsorted(key, key - sec, side="left")                         # windows never cross customers
            cnt = i - st
            mean_w = np.where(cnt > 0, (cs[i] - cs[st]) / np.maximum(cnt, 1), mean_prev)
            return cnt, mean_w
        c1, _ = window(86400); c7, m7 = window(7 * 86400); c30, m30 = window(30 * 86400)
        cols["log_cnt_1d"], cols["log_cnt_7d"] = np.log1p(c1), np.log1p(c7)
        cols["log_ratio_mean7"] = np.log1p(amt) - np.log1p(m7)
        cols["log_ratio_mean30"] = np.log1p(amt) - np.log1p(m30)
        cols["velocity"] = np.log1p(c1) - np.log1p(c7 / 7.0)
    F = pd.DataFrame(cols)
    tx["pos"] = pos
    tx["period"] = np.where(tx.day < cfg["train_days"], 0,
                    np.where(tx.day < cfg["train_days"] + cfg["cal_days"], 1, 2)).astype(np.int8)
    fit_rows = (tx.period == 0) & (tx.is_fraud == 0) & (tx.pos >= cfg["washout"])
    mu, sd = F[fit_rows].mean(), F[fit_rows].std() + 1e-8
    U = ((F - mu) / sd).clip(-6, 6).values.astype(np.float32)
    return tx, U

def smooth_scores(score, pos, w, mode="mean"):
    """Causal per-customer smoothing of log(1+score) over the customer's last w transactions.
    Rows must be sorted by (customer, time) - they are. Purely local post-processing: no extra communication."""
    if not w or w <= 1: return score
    z = np.log1p(score); i = np.arange(len(z))
    if mode == "mean":
        start = i - np.minimum(w - 1, pos); cs = np.concatenate([[0.0], np.cumsum(z)])
        return (cs[i + 1] - cs[start]) / (i - start + 1)
    out = z.copy()
    for lag in range(1, w):
        ok = pos >= lag; out[ok] = np.maximum(out[ok], z[i[ok] - lag])
    return out
