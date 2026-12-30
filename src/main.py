"""Run the complete research pipeline from the repository root."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, precision_score, recall_score, f1_score)
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from scipy.stats import wilcoxon
from .config import CFG as DEFAULT_CFG, ADAPT as DEFAULT_ADAPT
from .dataset import generate_profiles, generate_transactions, add_fraud_scenarios
from .features import prepare, smooth_scores
from .reservoir import compute_states
from .mdrs import GaussStats, MDRS
from .evaluation import metrics, card_precision_topk, metrics_client_thr
from .federated import make_clients, run_fed, client_stats_list, merge_stats, blended_raw_scores
from .experiments import study_one_seed, NAMES
from .adaptive import adaptive_one_seed


def display(value):
    """Print tabular results in a terminal instead of a notebook."""
    print(value.to_string() if hasattr(value, "to_string") else value)


def main(cfg=None, adapt=None, output_dir=None):
    """Run the original experimental sequence; save results separately by default."""
    CFG = dict(DEFAULT_CFG if cfg is None else cfg)
    ADAPT = dict(DEFAULT_ADAPT if adapt is None else adapt)
    OUT = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent.parent / "reproduced_results"
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(CFG["seed"])
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3})

    t0 = time.time()
    customers, terminals = generate_profiles(CFG, rng)
    tx_raw = generate_transactions(customers, terminals, CFG, rng)
    tx_raw = add_fraud_scenarios(tx_raw, CFG, rng)
    print(f"Stage 1 done in {time.time()-t0:.1f}s | {len(tx_raw):,} transactions, "
          f"{tx_raw.is_fraud.sum():,} frauds ({100*tx_raw.is_fraud.mean():.2f}%)")
    for s, name in [(1, "S1 high amount"), (2, "S2 compromised terminal"), (4, "S3 leaked card (x5)")]:
        print(f"  {name:26s}: {(tx_raw.scenario & s > 0).sum():,}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 3.6))
    daily = tx_raw.groupby("day").agg(n=("is_fraud", "size"), f=("is_fraud", "sum"))
    ax[0].plot(daily.n, label="transactions"); ax[0].set_title("Transactions per day"); ax[0].set_xlabel("day")
    ax2 = ax[0].twinx(); ax2.plot(daily.f, color="C3", label="frauds"); ax2.set_ylabel("frauds", color="C3"); ax2.grid(False)
    ax[1].hist(tx_raw.amount[tx_raw.is_fraud == 0].clip(upper=400), bins=60, alpha=.7, density=True, label="legit")
    ax[1].hist(tx_raw.amount[tx_raw.is_fraud == 1].clip(upper=400), bins=60, alpha=.7, density=True, label="fraud")
    ax[1].set_title("Amount distribution (clipped at 400)"); ax[1].legend()
    sc = tx_raw[tx_raw.is_fraud == 1].scenario
    ax[2].bar(["S1", "S2", "S3"], [(sc & 1 > 0).sum(), (sc & 2 > 0).sum(), (sc & 4 > 0).sum()], color=["C0", "C1", "C2"])
    ax[2].set_title("Fraud transactions per scenario (flags may overlap)")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig1_dataset.png"); plt.close()

    tx, U = prepare(tx_raw, CFG)
    y = tx.is_fraud.values
    pos_arr = tx.pos.values
    post = lambda sc: smooth_scores(sc, pos_arr, CFG["smooth_window"], CFG["smooth_mode"])   # switchable improvement 2
    m_train_fit = ((tx.period == 0) & (tx.is_fraud == 0) & (tx.pos >= CFG["washout"])).values
    m_cal, m_test = (tx.period == 1).values, (tx.period == 2).values
    print(f"input matrix U: {U.shape} ({'rich' if CFG['use_rich_features'] else 'base'} features)")
    print(f"train(normal, fit) {m_train_fit.sum():,} | calibration {m_cal.sum():,} ({y[m_cal].sum()} fraud) | "
          f"test {m_test.sum():,} ({y[m_test].sum()} fraud, {100*y[m_test].mean():.2f}%)")

    def make_states(cfg, n_res=None):
        return compute_states(U, tx, cfg, n_res)

    t0 = time.time()
    S = make_states(CFG)
    t_reservoir = time.time() - t0
    print(f"Reservoir states: {S.shape} ({S.nbytes/1e6:.0f} MB) in {t_reservoir:.1f}s")

    K_TOP = max(1, int(CFG["topk_frac"] * CFG["n_customers"]))
    cust_id, day_arr = tx.customer_id.values, tx.day.values

    t0 = time.time()
    central_stats = GaussStats.from_batch(S[m_train_fit])
    central = MDRS(central_stats, CFG["ridge"])
    t_central_fit = time.time() - t0
    sc_all_central = post(central.score(S))
    thr_central = np.quantile(sc_all_central[m_cal], CFG["threshold_q"])
    res_central = metrics(sc_all_central[m_test], y[m_test], thr_central)
    res_central["CardPrec@k"] = card_precision_topk(cust_id[m_test], day_arr[m_test], sc_all_central[m_test], y[m_test], K_TOP)
    print("Centralised MDRS:", {k: round(v, 4) for k, v in res_central.items()}, f"| fit {t_central_fit*1000:.0f} ms")

    fed = {}
    for mode in ["segment", "random"]:
        cmap = make_clients(customers, CFG, mode, np.random.default_rng(CFG["seed"] + 1))
        fed[mode] = run_fed(cmap, S, CFG, mode, cust_id=cust_id, tx=tx, m_train_fit=m_train_fit, m_test=m_test, m_cal=m_cal, y=y, post=post, day_arr=day_arr, K_TOP=K_TOP, sc_all_central=sc_all_central)
    print("\nIncremental behaviour (segment split):")
    display(fed["segment"][1]["hist"].round(4))

    # ---- Local-only (no federation), segment split ----
    cl = fed["segment"][1]["client"]
    sc_local = np.zeros(len(tx)); pred_local = np.zeros(len(tx), bool)
    for k in range(CFG["n_clients"]):
        mk = cl == k
        sc_local[mk] = MDRS(GaussStats.from_batch(S[m_train_fit & mk]), CFG["ridge"]).score(S[mk])
    sc_local = post(sc_local)
    for k in range(CFG["n_clients"]):
        mk = cl == k
        pred_local[mk] = sc_local[mk] > np.quantile(sc_local[mk & m_cal], CFG["threshold_q"])
    res_local = dict(AUC=roc_auc_score(y[m_test], sc_local[m_test]), AP=average_precision_score(y[m_test], sc_local[m_test]),
                     Precision=precision_score(y[m_test], pred_local[m_test], zero_division=0),
                     Recall=recall_score(y[m_test], pred_local[m_test]), F1=f1_score(y[m_test], pred_local[m_test], zero_division=0),
                     CardPrec_at_k=None)
    res_local["CardPrec@k"] = card_precision_topk(cust_id[m_test], day_arr[m_test], sc_local[m_test], y[m_test], K_TOP)
    res_local.pop("CardPrec_at_k")

    # ---- Raw-feature Mahalanobis (no reservoir) ----
    raw_model = MDRS(GaussStats.from_batch(U[m_train_fit]), CFG["ridge"])
    sc_raw = post(raw_model.score(U)); thr_raw = np.quantile(sc_raw[m_cal], CFG["threshold_q"])
    res_raw = metrics(sc_raw[m_test], y[m_test], thr_raw)
    res_raw["CardPrec@k"] = card_precision_topk(cust_id[m_test], day_arr[m_test], sc_raw[m_test], y[m_test], K_TOP)

    # ---- Isolation Forest (raw features) ----
    rs = np.random.default_rng(0)
    fit_idx = rs.choice(np.flatnonzero(m_train_fit), min(100_000, m_train_fit.sum()), replace=False)
    iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1).fit(U[fit_idx])
    sc_iso = post(-iso.score_samples(U)); thr_iso = np.quantile(sc_iso[m_cal], CFG["threshold_q"])
    res_iso = metrics(sc_iso[m_test], y[m_test], thr_iso)
    res_iso["CardPrec@k"] = card_precision_topk(cust_id[m_test], day_arr[m_test], sc_iso[m_test], y[m_test], K_TOP)

    # ---- Personalised Fed-MDRS: lam*local + (1-lam)*global (improvement 5) ----
    rows_res = {"Centralised MDRS": res_central,
                "Fed MDRS (segment clients)": fed["segment"][0],
                "Fed MDRS (random clients)": fed["random"][0],
                "Local-only MDRS (segment)": res_local}
    if CFG["use_blend"]:
        K_ = CFG["n_clients"]
        loc_st = client_stats_list(S, m_train_fit, cl, K_); glob_st = merge_stats(loc_st, S.shape[1])
        lams = CFG["lam_grid"] if CFG["blend_lambda"] is None else [CFG["blend_lambda"]]
        cand = {l: post(blended_raw_scores(S, cl, loc_st, glob_st, l, CFG["ridge"])) for l in lams}
        best_lam = max(lams, key=lambda l: roc_auc_score(y[m_cal], cand[l][m_cal]))
        sc_blend = cand[best_lam]
        res_blend, _ = metrics_client_thr(sc_blend, cl, y, m_cal, m_test, cust_id, day_arr, K_TOP, CFG["threshold_q"], K_)
        rows_res[f"Personalised Fed-MDRS (lam={best_lam})"] = res_blend
        print("lambda sweep (calibration AUC):", {l: round(roc_auc_score(y[m_cal], cand[l][m_cal]), 4) for l in lams})
    rows_res["Raw-feature Mahalanobis"] = res_raw
    rows_res["Isolation Forest (raw)"] = res_iso
    results = pd.DataFrame(rows_res).T
    results.to_csv(f"{OUT}/results_table.csv")
    display(results.round(4))

    # ---- Per-scenario recall at the federated threshold ----
    sc_f, thr_f = fed["segment"][1]["scores"], fed["segment"][1]["thr"]
    sc_test_flags = tx.scenario.values[m_test]
    rows = []
    for name, bit in [("S1 high amount", 1), ("S2 compromised terminal", 2), ("S3 leaked card x5", 4)]:
        mk = (sc_test_flags & bit) > 0
        rows.append(dict(scenario=name, n_fraud_test=int(mk.sum()),
                         recall_FedMDRS=float((sc_f[m_test][mk] > thr_f).mean()) if mk.any() else np.nan,
                         recall_RawMahalanobis=float((sc_raw[m_test][mk] > thr_raw).mean()) if mk.any() else np.nan,
                         recall_IsoForest=float((sc_iso[m_test][mk] > thr_iso).mean()) if mk.any() else np.nan))
    per_scen = pd.DataFrame(rows); per_scen.to_csv(f"{OUT}/per_scenario_recall.csv", index=False)
    display(per_scen.round(3))

    # ---- Communication & computation ----
    fi = fed["segment"][1]
    d = S.shape[1]
    raw_state_bytes = 4 * d * m_train_fit.sum()
    raw_tx_bytes = 4 * U.shape[1] * m_train_fit.sum()
    comm = pd.DataFrame({
        "what is sent to the server": ["Raw reservoir states (centralised)", f"Raw scaled features ({U.shape[1]}-dim, centralised)", "Fed MDRS statistics (n, mean, M2)"],
        "total MB": [raw_state_bytes / 1e6, raw_tx_bytes / 1e6, fi["bytes"] / 1e6]})
    comm["reduction vs raw states"] = raw_state_bytes / (comm["total MB"] * 1e6)
    display(comm.round(3))
    comp = pd.DataFrame({"stage": ["Centralised fit (all data on one machine)", "Fed: clients (parallel, summed over rounds)", "Fed: server merge + Cholesky (summed over rounds)"],
                         "seconds": [t_central_fit, fi["client_time"], fi["server_time"]]})
    display(comp.round(4))
    print(f"Reservoir state generation (done once, locally by each client): {t_reservoir:.1f}s for {len(tx):,} tx")
    comm.to_csv(f"{OUT}/communication.csv", index=False); comp.to_csv(f"{OUT}/computation.csv", index=False)

    # ---- Figures ----
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    # (a) score distributions
    sc_te = sc_all_central[m_test]
    bins = np.logspace(np.log10(max(sc_te.min(), 1e-1)), np.log10(sc_te.max()), 70)
    ax[0, 0].hist(sc_te[y[m_test] == 0], bins=bins, alpha=.7, density=True, label="legit")
    ax[0, 0].hist(sc_te[y[m_test] == 1], bins=bins, alpha=.7, density=True, label="fraud")
    ax[0, 0].axvline(thr_central, color="k", ls="--", label="threshold"); ax[0, 0].set_xscale("log")
    ax[0, 0].set_title("Centralised MDRS: anomaly score (Mahalanobis d²)"); ax[0, 0].legend()
    # (b) ROC
    for name, s in [("Centralised MDRS", sc_all_central), ("Fed MDRS (segment)", sc_f), ("Local-only MDRS", sc_local),
                    ("Raw Mahalanobis", sc_raw), ("Isolation Forest", sc_iso)]:
        fpr, tpr, _ = roc_curve(y[m_test], s[m_test]); ax[0, 1].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y[m_test], s[m_test]):.3f})")
        p, r_, _ = precision_recall_curve(y[m_test], s[m_test]); ax[0, 2].plot(r_, p, label=f"{name} ({average_precision_score(y[m_test], s[m_test]):.3f})")
    ax[0, 1].plot([0, 1], [0, 1], "k:"); ax[0, 1].set_title("ROC (test)"); ax[0, 1].set_xlabel("FPR"); ax[0, 1].set_ylabel("TPR"); ax[0, 1].legend(fontsize=8)
    ax[0, 2].set_title("Precision-Recall (test)"); ax[0, 2].set_xlabel("Recall"); ax[0, 2].set_ylabel("Precision"); ax[0, 2].legend(fontsize=8)
    # (d) incremental learning curve
    for mode, c in [("segment", "C0"), ("random", "C1")]:
        h = fed[mode][1]["hist"]; ax[1, 0].plot(h.train_days, h.AUC, "o-", color=c, label=f"AUC ({mode})")
        ax[1, 0].plot(h.train_days, h.AP, "s--", color=c, label=f"AP ({mode})")
    ax[1, 0].axhline(res_central["AUC"], color="k", ls=":", label="centralised AUC"); ax[1, 0].set_xlabel("days of training data aggregated (rounds)")
    ax[1, 0].set_title("Inc-Fed MDRS: quality vs communication rounds"); ax[1, 0].legend(fontsize=8)
    # (e) per-scenario recall
    w = .25; x = np.arange(len(per_scen))
    for i, (col, lab) in enumerate([("recall_FedMDRS", "Fed MDRS"), ("recall_RawMahalanobis", "Raw Mahalanobis"), ("recall_IsoForest", "Isolation Forest")]):
        ax[1, 1].bar(x + (i - 1) * w, per_scen[col], w, label=lab)
    ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(per_scen.scenario, fontsize=8); ax[1, 1].set_title("Recall per fraud scenario (test)"); ax[1, 1].legend(fontsize=8)
    # (f) communication
    ax[1, 2].bar(["raw states", "raw features", "Fed stats"], comm["total MB"], color=["C3", "C1", "C2"]); ax[1, 2].set_yscale("log")
    ax[1, 2].set_ylabel("MB (log)"); ax[1, 2].set_title("Total upload to server")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig2_results.png"); plt.close()

    idx = rs.choice(np.flatnonzero(m_test), min(30_000, m_test.sum()), replace=False)
    Z = PCA(2).fit_transform(S[idx])
    plt.figure(figsize=(6, 5))
    plt.scatter(*Z[y[idx] == 0].T, s=2, alpha=.3, label="legit")
    plt.scatter(*Z[y[idx] == 1].T, s=6, alpha=.8, color="C3", label="fraud")
    plt.title("Reservoir states (test, PCA)"); plt.legend(markerscale=4); plt.tight_layout(); plt.savefig(f"{OUT}/fig3_pca.png"); plt.close()

    if CFG["run_study"]:
        all_runs, all_chosen, all_lam = [], [], []
        for sd_ in CFG["study_seeds"]:
            t0 = time.time(); runs, chosen, lam_rows = study_one_seed(sd_, CFG)
            all_runs.append(runs); all_chosen.append(chosen); all_lam += lam_rows
            print(f"seed {sd_}: done in {time.time()-t0:.0f}s | chosen {chosen}")
        long = pd.DataFrame([dict(seed=sd_, config=NAMES[k], **m) for sd_, runs in zip(CFG["study_seeds"], all_runs) for k, m in runs.items()])
        long.to_csv(f"{OUT}/study_per_seed.csv", index=False)
        cols = ["AUC", "AP", "F1", "Recall", "Precision", "CardPrec@k", "Recall_S3"]
        mean, std = long.groupby("config")[cols].mean(), long.groupby("config")[cols].std()
        table = mean.copy().astype(object)
        for cname in cols: table[cname] = [f"{m:.3f} ± {s_:.3f}" for m, s_ in zip(mean[cname], std[cname].fillna(0))]
        table = table.loc[list(NAMES.values())]; table.to_csv(f"{OUT}/study_summary.csv"); display(table)
        base = long[long.config == NAMES["A"]].set_index("seed")[cols]
        delta = {n: (long[long.config == n].set_index("seed")[cols] - base).mean() for n in list(NAMES.values())[1:]}
        print("Mean paired improvement over baseline A (same seeds):"); display(pd.DataFrame(delta).T.round(4))
        print("Per-seed AUC (check the gain is consistent, not luck):"); display(long.pivot(index="config", columns="seed", values="AUC").loc[list(NAMES.values())].round(4))

    if CFG["run_study"]:
        fig, ax = plt.subplots(1, 3, figsize=(17, 4))
        names = list(NAMES.values()); x = np.arange(len(names))
        for a, met in zip(ax[:2], ["AUC", "AP"]):
            a.bar(x, mean.loc[names, met], yerr=std.loc[names, met].fillna(0), color=["C7", "C0", "C1", "C2", "C3", "C4"], capsize=4)
            a.set_xticks(x); a.set_xticklabels([n.split(" ", 1)[0] for n in names]); a.set_title(f"{met} (mean ± std over {len(CFG['study_seeds'])} seeds)")
            lo = max(0, mean.loc[names, met].min() - 0.08); a.set_ylim(lo, None)
        ll = pd.DataFrame(all_lam).groupby("lam")[["cal_AUC", "test_AUC"]].mean()
        ax[2].plot(ll.index, ll.cal_AUC, "o-", label="calibration AUC"); ax[2].plot(ll.index, ll.test_AUC, "s-", label="test AUC")
        ax[2].set_xlabel("lam  (0 = global Fed-MDRS, 1 = local-only)"); ax[2].set_title("Personalisation sweep (config D)"); ax[2].legend()
        plt.tight_layout(); plt.savefig(f"{OUT}/fig4_improvement_study.png"); plt.close()

    if CFG["run_ablation"]:
        abl = []
        for nr in CFG["ablation_n_res"]:
            S_a = make_states(CFG, nr)
            mdl = MDRS(GaussStats.from_batch(S_a[m_train_fit]), CFG["ridge"]); s_a = mdl.score(S_a)
            abl.append(dict(n_res=nr, AUC=roc_auc_score(y[m_test], s_a[m_test]), AP=average_precision_score(y[m_test], s_a[m_test]),
                            stats_floats_per_round=1 + nr + nr * (nr + 1) // 2))
            del S_a
        abl = pd.DataFrame(abl); abl.to_csv(f"{OUT}/ablation_nres.csv", index=False); display(abl.round(4))

    t0 = time.time(); adapt_out, grids = [], []
    for sd_ in ADAPT["seeds"]:
        t1 = time.time(); o, g = adaptive_one_seed(sd_, CFG, ADAPT); adapt_out.append(o); grids.append(g)
        print(f"seed {sd_}: {o['n_candidates']} configs in {time.time()-t1:.0f}s | selected (rho, in_scale, leak) = {o['selected']} | "
              f"test AP adaptive {o['adaptive']['AP']:.3f} vs default {o['baseline']['AP']:.3f}")
    print(f"total {time.time()-t0:.0f}s")

    # ---- tables ----
    grid_all = pd.concat(grids, ignore_index=True); grid_all.to_csv(f"{OUT}/adaptive_grid_all_seeds.csv", index=False)
    mcols = ["AUC", "AP", "Precision", "Recall", "F1", "CardPrec@k"]
    per_seed = pd.DataFrame([dict(seed=o["seed"], method=nm, rho=o[ck][0], input_scale=o[ck][1], leak=o[ck][2], **o[k_])
                             for o in adapt_out
                             for k_, ck, nm in [("baseline", "default", "Default (hand-set)"), ("adaptive", "selected", "Adaptive (cal-selected)")]])
    per_seed.to_csv(f"{OUT}/adaptive_per_seed.csv", index=False)
    mean_, std_ = per_seed.groupby("method")[mcols].mean(), per_seed.groupby("method")[mcols].std()
    summ = mean_.copy().astype(object)
    for cn in mcols: summ[cn] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(mean_[cn], std_[cn])]
    summ = summ.loc[["Default (hand-set)", "Adaptive (cal-selected)"]]; summ.to_csv(f"{OUT}/adaptive_summary.csv"); display(summ)

    piv = lambda m: per_seed.pivot(index="seed", columns="method", values=m)
    cmp_rows = []
    for m in ["AP", "AUC", "F1", "Recall", "Precision", "CardPrec@k"]:
        p = piv(m); d = p["Adaptive (cal-selected)"] - p["Default (hand-set)"]
        try: pv = wilcoxon(d).pvalue if (d != 0).any() else 1.0
        except ValueError: pv = np.nan
        cmp_rows.append(dict(metric=m, mean_gain=d.mean(), std_gain=d.std(), seeds_improved=f"{int((d > 0).sum())}/{len(d)}",
                             seeds_worse=int((d < 0).sum()), wilcoxon_p=pv))
    cmp = pd.DataFrame(cmp_rows).set_index("metric"); cmp.to_csv(f"{OUT}/adaptive_paired_gain.csv")
    print("Paired (same seed) gain of adaptive over default, test set:"); display(cmp.round(4))
    print("Per-seed test PR-AUC / ROC-AUC:"); display(pd.concat([piv("AP").add_prefix("AP | "), piv("AUC").add_prefix("AUC | ")], axis=1).round(4))

    sel_df = pd.DataFrame([dict(seed=o["seed"], rho=o["selected"][0], input_scale=o["selected"][1], leak=o["selected"][2],
                                regret_AP=o["oracle_AP"] - o["adaptive"]["AP"], cal_test_spearman=o["cal_test_spearman"]) for o in adapt_out])
    print("Selected parameters per seed (+ regret vs. an oracle that peeks at the test set; + rank-corr. of calibration vs test PR-AUC over the grid):")
    display(sel_df.round(4))
    print(f"mean regret vs oracle (test PR-AUC): {sel_df.regret_AP.mean():.4f} | mean calibration->test Spearman: {sel_df.cal_test_spearman.mean():.3f}")
    print("most frequently selected:", {n: sel_df[n].value_counts().to_dict() for n in ["rho", "input_scale", "leak"]})

    # ---- figure ----
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
    p = piv("AP"); sd = p.index.values
    ax[0].plot(sd, p["Default (hand-set)"], "o-", label="default"); ax[0].plot(sd, p["Adaptive (cal-selected)"], "s-", label="adaptive")
    ax[0].set_xlabel("seed"); ax[0].set_ylabel("test PR-AUC"); ax[0].set_title("Test PR-AUC per seed"); ax[0].legend()
    h = grid_all.groupby(["leak", "input_scale"]).cal_AP.mean().unstack()
    im = ax[1].imshow(h.values, aspect="auto", origin="lower", cmap="viridis")
    ax[1].set_xticks(range(len(h.columns))); ax[1].set_xticklabels(h.columns); ax[1].set_yticks(range(len(h.index))); ax[1].set_yticklabels(h.index)
    ax[1].set_xlabel("input scale"); ax[1].set_ylabel("leak rate"); ax[1].set_title("Calibration PR-AUC (mean over seeds & rho)"); ax[1].grid(False); plt.colorbar(im, ax=ax[1])
    ax[2].scatter(grid_all.cal_AP, grid_all.diag_test_AP, s=8, alpha=.4); lim = [grid_all.cal_AP.min(), grid_all.cal_AP.max()]
    ax[2].set_xlabel("calibration PR-AUC"); ax[2].set_ylabel("test PR-AUC (diagnostic only)"); ax[2].set_title("Does calibration rank configs like test does?")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig5_adaptive_reservoir.png"); plt.close()

    """## Automatic summary (copy into your presentation)"""

    best = results["AUC"].idxmax()
    fs = results.loc["Fed MDRS (segment clients)"]; ce = results.loc["Centralised MDRS"]
    pers = [i for i in results.index if i.startswith("Personalised")]
    summary = f"""
    SUMMARY
    - Data: {len(tx):,} transactions, {CFG['n_customers']} customers, {CFG['n_days']} days, fraud rate {100*y.mean():.2f}%.
    - Split by time: train {CFG['train_days']} d | calibration {CFG['cal_days']} d | test {CFG['n_days']-CFG['train_days']-CFG['cal_days']} d.
    - Federated vs centralised: max relative score difference {fed['segment'][1]['gap']:.1e} (exact merge => equivalent model).
    - Test AUC: centralised {ce.AUC:.3f} | federated {fs.AUC:.3f} | local-only {results.loc['Local-only MDRS (segment)'].AUC:.3f} | raw-feature {results.loc['Raw-feature Mahalanobis'].AUC:.3f} | IsoForest {results.loc['Isolation Forest (raw)'].AUC:.3f}
    - Best AUC overall: {best}.
    - Active switches: rich_features={CFG['use_rich_features']}, smoothing={CFG['smooth_mode']}/{CFG['smooth_window']}, blend={CFG['use_blend']}{(' -> ' + pers[0] + f' AUC {results.loc[pers[0]].AUC:.3f}') if pers else ''}.
    - Communication: {comm.iloc[2,1]:.2f} MB of statistics vs {comm.iloc[0,1]:.1f} MB raw states ({comm.iloc[2,2]:.0f}x less); no raw transactions leave a client.
    """
    print(summary); (OUT / "summary.txt").write_text(summary, encoding="utf-8")
    (OUT / "config.json").write_text(json.dumps(CFG, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Directory for regenerated results")
    args = parser.parse_args()
    main(output_dir=args.output_dir)
