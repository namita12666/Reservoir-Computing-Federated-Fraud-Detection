"""Incremental federated aggregation and personalised models."""

import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from .mdrs import GaussStats, MDRS
from .evaluation import metrics, card_precision_topk

def make_clients(customers, cfg, mode, rng):
    K = cfg["n_clients"]
    if mode == "segment":
        return pd.qcut(customers.mean_amount.rank(method="first"), K, labels=False).values
    return rng.integers(0, K, len(customers))

def run_fed(client_of_customer, S, cfg, tag, *, cust_id, tx, m_train_fit, m_test, m_cal, y, post, day_arr, K_TOP, sc_all_central):
    """Simulate incremental client aggregation using explicitly supplied experiment context."""
    K, d = cfg["n_clients"], S.shape[1]
    client = client_of_customer[cust_id]
    rnd = (tx.day.values // cfg["round_days"])
    n_rounds = int(np.ceil(cfg["train_days"] / cfg["round_days"]))
    server, hist, bytes_stats, client_time, server_time = GaussStats(d), [], 0, 0.0, 0.0
    for r in range(n_rounds):
        t_round, msgs = [], []
        for k in range(K):
            rows = np.flatnonzero(m_train_fit & (client == k) & (rnd == r))
            t0 = time.perf_counter(); st = GaussStats.from_batch(S[rows]); t_round.append(time.perf_counter() - t0)
            msgs.append(st)
            bytes_stats += 4 * st.n_floats() if st.n > 0 else 0           # float32 payload
        client_time += max(t_round)                                       # clients run in parallel
        t0 = time.perf_counter()
        for st in msgs: server.merge(st)
        model = MDRS(server, cfg["ridge"]); server_time += time.perf_counter() - t0
        s_te = post(model.score(S))[m_test]
        hist.append(dict(round=r + 1, train_days=min((r + 1) * cfg["round_days"], cfg["train_days"]), n_states=server.n,
                         AUC=roc_auc_score(y[m_test], s_te), AP=average_precision_score(y[m_test], s_te), cum_bytes=bytes_stats))
    sc_all = post(model.score(S))
    thr = np.quantile(sc_all[m_cal], cfg["threshold_q"])
    res = metrics(sc_all[m_test], y[m_test], thr)
    res["CardPrec@k"] = card_precision_topk(cust_id[m_test], day_arr[m_test], sc_all[m_test], y[m_test], K_TOP)
    gap = np.max(np.abs(sc_all - sc_all_central) / (1 + np.abs(sc_all_central)))
    print(f"[{tag}] Fed-MDRS:", {k: round(v, 4) for k, v in res.items()}, f"| max rel. score diff vs central: {gap:.2e}")
    info = dict(hist=pd.DataFrame(hist), scores=sc_all, thr=thr, bytes=bytes_stats, client_time=client_time,
                server_time=server_time, client=client, gap=gap)
    return res, info

def client_stats_list(S_, fit_mask, client, K):
    return [GaussStats.from_batch(S_[fit_mask & (client == k)]) for k in range(K)]

def merge_stats(lst, d):
    g = GaussStats(d)
    for st in lst: g.merge(st)
    return g

def blended_raw_scores(S_, client, local, glob, lam, ridge):
    out = np.empty(len(S_))
    for k, loc in enumerate(local):
        mdl = MDRS.from_moments(lam * loc.mean + (1 - lam) * glob.mean, lam * loc.cov() + (1 - lam) * glob.cov(), ridge)
        mk = client == k; out[mk] = mdl.score(S_[mk])
    return out
