"""Calibration-selected reservoir hyperparameters and per-seed diagnostics."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from .dataset import generate_profiles, generate_transactions, add_fraud_scenarios
from .features import prepare, smooth_scores
from .reservoir import Reservoir, compute_states
from .mdrs import GaussStats, MDRS
from .evaluation import metrics, card_precision_topk, metrics_client_thr
from .federated import client_stats_list, merge_stats, blended_raw_scores
import itertools
from scipy.stats import spearmanr

def select_config(grid_df, tol):
    """Model selection on CALIBRATION metrics only.
    1) PR-AUC (average precision) is the primary criterion (fraud is ~1% of transactions).
    2) every config within `tol` of the best PR-AUC is treated as a tie, and ROC-AUC picks the winner among them."""
    best_ap = grid_df.cal_AP.max()
    tied = grid_df[grid_df.cal_AP >= best_ap - tol]
    return tied.loc[tied.cal_AUC.idxmax()]

def adaptive_one_seed(seed, cfg, adapt):
    c = dict(cfg); c["seed"] = seed; c["res_seed"] = seed
    r = np.random.default_rng(seed)
    cu, te = generate_profiles(c, r)
    raw = add_fraud_scenarios(generate_transactions(cu, te, c, r), c, r)
    tx_, U_ = prepare(raw, c)                                          # causal features, train-only scaler
    y_ = tx_.is_fraud.values
    fit_ = ((tx_.period == 0) & (tx_.is_fraud == 0) & (tx_.pos >= c["washout"])).values
    mc_, mt_ = (tx_.period == 1).values, (tx_.period == 2).values
    cust_, day_ = tx_.customer_id.values, tx_.day.values
    k_top = max(1, int(c["topk_frac"] * c["n_customers"]))
    cid, pos_ = cust_, tx_.pos.values

    default = (c["spectral_radius"], c["input_scale"], c["leak"])
    grid = list(itertools.product(adapt["rho_grid"], adapt["input_scale_grid"], adapt["leak_grid"]))
    if default not in grid: grid.append(default)                         # the hand-set config is always a candidate / baseline

    rows, scores = [], {}
    for rho, isc, lk in grid:
        res = Reservoir(U_.shape[1], c["n_res"], rho, lk, isc, c["density"], c["res_seed"])   # same architecture, new scalars
        S_ = res.run(U_, cid, pos_)
        sc = MDRS(GaussStats.from_batch(S_[fit_]), c["ridge"]).score(S_)  # centralised == federated (exact merge)
        scores[(rho, isc, lk)] = sc
        rows.append(dict(seed=seed, rho=rho, input_scale=isc, leak=lk,
                         cal_AUC=roc_auc_score(y_[mc_], sc[mc_]), cal_AP=average_precision_score(y_[mc_], sc[mc_]),
                         # test numbers of non-selected configs are stored ONLY for post-hoc diagnostics (oracle / regret);
                         # select_config() never sees them.
                         diag_test_AUC=roc_auc_score(y_[mt_], sc[mt_]), diag_test_AP=average_precision_score(y_[mt_], sc[mt_])))
        del S_
    gdf = pd.DataFrame(rows)

    def test_eval(key):                                                  # untouched test set, threshold from calibration only
        sc = scores[key]; thr = np.quantile(sc[mc_], c["threshold_q"])
        m = metrics(sc[mt_], y_[mt_], thr)
        m["CardPrec@k"] = card_precision_topk(cust_[mt_], day_[mt_], sc[mt_], y_[mt_], k_top)
        return m

    sel = select_config(gdf, adapt["ap_tol"])
    key = (float(sel.rho), float(sel.input_scale), float(sel.leak))
    out = dict(seed=seed, selected=key, default=default, n_candidates=len(grid),
               adaptive=test_eval(key), baseline=test_eval(default),
               oracle_AP=gdf.diag_test_AP.max(), cal_test_spearman=spearmanr(gdf.cal_AP, gdf.diag_test_AP)[0])
    return out, gdf
