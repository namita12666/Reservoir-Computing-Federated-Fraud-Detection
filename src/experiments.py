"""Multi-seed feature and architecture ablation study."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from .dataset import generate_profiles, generate_transactions, add_fraud_scenarios
from .features import prepare, smooth_scores
from .reservoir import Reservoir, compute_states
from .mdrs import GaussStats, MDRS
from .evaluation import metrics, card_precision_topk, metrics_client_thr
from .federated import client_stats_list, merge_stats, blended_raw_scores

def study_one_seed(seed, cfg):
    c = dict(cfg); c["seed"] = seed; c["res_seed"] = seed
    r = np.random.default_rng(seed)
    cu, te = generate_profiles(c, r)
    t0_ = add_fraud_scenarios(generate_transactions(cu, te, c, r), c, r)
    K = c["n_clients"]; q = c["threshold_q"]
    cmap = pd.qcut(cu.mean_amount.rank(method="first"), K, labels=False).values
    runs, chosen, lam_rows = {}, {}, []
    smooth_grid = [(m, w) for m in ["mean", "max"] for w in [3, 5, 10, 20]]
    base_leak = min(c["leak_grid"])                                    # the original v1 setting (0.3)
    for rich in (False, True):
        tx_, U_ = prepare(t0_, c, rich)
        y_ = tx_.is_fraud.values; pos_ = tx_.pos.values; cl_ = cmap[tx_.customer_id.values]
        fit_ = ((tx_.period == 0) & (tx_.is_fraud == 0) & (tx_.pos >= c["washout"])).values
        mc_, mt_ = (tx_.period == 1).values, (tx_.period == 2).values
        cust_, day_ = tx_.customer_id.values, tx_.day.values; scen_ = tx_.scenario.values
        k_top = max(1, int(c["topk_frac"] * c["n_customers"]))
        def ev(sc):
            m, pred = metrics_client_thr(sc, cl_, y_, mc_, mt_, cust_, day_, k_top, q, K)
            for bit, nm in [(1, "S1"), (2, "S2"), (4, "S3")]:
                mk = mt_ & ((scen_ & bit) > 0); m["Recall_" + nm] = float(pred[mk].mean()) if mk.any() else np.nan
            return m
        def fit_global(S_):
            loc = client_stats_list(S_, fit_, cl_, K); glob = merge_stats(loc, S_.shape[1])
            return loc, glob, MDRS(glob, c["ridge"]).score(S_)
        cal_auc = lambda sc: roc_auc_score(y_[mc_], sc[mc_])
        sm_best = lambda raw: max(smooth_grid, key=lambda mw: cal_auc(smooth_scores(raw, pos_, mw[1], mw[0])))
        S_ = compute_states(U_, tx_, dict(c, leak=base_leak)); loc, glob, raw_g = fit_global(S_)
        if not rich:
            runs["A"] = ev(raw_g)
            m, w = sm_best(raw_g); chosen["B_smooth"] = (m, w)
            runs["B"] = ev(smooth_scores(raw_g, pos_, w, m))
        else:
            runs["C"] = ev(raw_g)
            best_leak, best_cal = base_leak, cal_auc(raw_g)           # tune leak rate on calibration AUC
            for lk in [l for l in c["leak_grid"] if l != base_leak]:
                S2 = compute_states(U_, tx_, dict(c, leak=lk)); l2, g2, r2 = fit_global(S2)
                if cal_auc(r2) > best_cal: best_leak, best_cal, S_, loc, glob, raw_g = lk, cal_auc(r2), S2, l2, g2, r2
                else: del S2
            chosen["leak"] = best_leak; runs["D"] = ev(raw_g)
            cands = {l: blended_raw_scores(S_, cl_, loc, glob, l, c["ridge"]) for l in c["lam_grid"]}
            for l, sc in cands.items():
                lam_rows.append(dict(seed=seed, lam=l, cal_AUC=cal_auc(sc), test_AUC=roc_auc_score(y_[mt_], sc[mt_])))
            bl = max(c["lam_grid"], key=lambda l: cal_auc(cands[l])); chosen["lam"] = bl; runs["E"] = ev(cands[bl])
            m, w = sm_best(raw_g); chosen["F_smooth"] = (m, w); runs["F"] = ev(smooth_scores(raw_g, pos_, w, m))
        del S_
    return runs, chosen, lam_rows

NAMES = {"A": "A baseline", "B": "B +smoothing", "C": "C +rich features", "D": "D +rich +tuned leak",
         "E": "E +rich +leak +personalised", "F": "F +rich +leak +smoothing"}
