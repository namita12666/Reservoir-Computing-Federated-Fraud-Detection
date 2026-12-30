"""Original experiment defaults and adaptive grid."""



CFG = dict(
    seed=42,
    # --- Stage 1: simulator (Fraud Detection Handbook style) ---
    n_customers=2000, n_terminals=10000, n_days=90, radius=5.0,
    # --- Stage 2: time split (days) ---
    train_days=49, cal_days=14,            # remaining days = test
    washout=3,                             # first k tx of each customer ignored when FITTING stats
    # --- Stage 3: reservoir ---
    n_res=100, spectral_radius=0.9, leak=0.6, input_scale=0.5, density=0.1, res_seed=0,
    # --- Stage 4/5 ---
    ridge=1e-3,                            # relative covariance regularisation
    n_clients=5,                           # federated clients (banks)
    round_days=7,                          # one communication round = one week of training data
    # --- Stage 6 ---
    threshold_q=0.99,                      # unsupervised threshold = quantile of calibration scores
    topk_frac=0.02,                        # card-precision@k, k = 2% of customers
    run_ablation=True, ablation_n_res=[20, 50, 100, 200],
    # --- Improvement switches (Stage 7 measures each one over several seeds) ---
    use_rich_features=True,                # 1) rolling, customer-relative features (12 instead of 6)
    leak_grid=[0.3, 0.6, 1.0],             # 2) reservoir leak rate is tuned on calibration AUC in Stage 7 (CFG["leak"]=0.6 is the value it picks most)
    smooth_window=0, smooth_mode="mean",   # 3) causal per-customer score smoothing; 0 = off. Measured: it HURTS here, see Stage 7 ("mean" or "max")
    use_blend=True, blend_lambda=None,     # 4) personalised = lam*local + (1-lam)*global stats; None = pick lam on calibration data
    lam_grid=[0.0, 0.25, 0.5, 0.75, 1.0],
    study_seeds=[0, 1, 2], run_study=True,
)

ADAPT = dict(
    rho_grid=[0.5, 0.9, 1.2],            # spectral radius
    input_scale_grid=[0.1, 0.5, 1.0],    # input scaling (W_in and bias)
    leak_grid=[0.3, 0.6, 1.0],           # leak rate
    seeds=list(range(10)),               # >= 10 independent repetitions (new data + new reservoir + new split each time)
    ap_tol=0.005,                        # PR-AUC values within this margin count as a tie -> AUC decides
)
