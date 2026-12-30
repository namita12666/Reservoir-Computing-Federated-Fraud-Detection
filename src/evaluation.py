"""Transaction and customer-level evaluation metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

def metrics(score, y, thr):
    pred = score > thr
    return dict(AUC=roc_auc_score(y, score), AP=average_precision_score(y, score),
                Precision=precision_score(y, pred, zero_division=0), Recall=recall_score(y, pred),
                F1=f1_score(y, pred, zero_division=0))

def card_precision_topk(customer, day, score, y, k):
    d = pd.DataFrame({"c": customer, "d": day, "s": score, "y": y}).groupby(["d", "c"]).agg(s=("s", "max"), y=("y", "max")).reset_index()
    vals = [g.nlargest(k, "s").y.mean() for _, g in d.groupby("d")]
    return float(np.mean(vals))

def metrics_client_thr(score, client, y_, m_cal_, m_test_, cust_, day_, k_top, q, K):
    """Each client sets its own threshold from ITS calibration scores (label-free), metrics pooled on the test period."""
    pred = np.zeros(len(score), bool)
    for k in range(K):
        mk = client == k; pred[mk] = score[mk] > np.quantile(score[mk & m_cal_], q)
    t = m_test_
    out = dict(AUC=roc_auc_score(y_[t], score[t]), AP=average_precision_score(y_[t], score[t]),
               Precision=precision_score(y_[t], pred[t], zero_division=0), Recall=recall_score(y_[t], pred[t]),
               F1=f1_score(y_[t], pred[t], zero_division=0))
    out["CardPrec@k"] = card_precision_topk(cust_[t], day_[t], score[t], y_[t], k_top)
    return out, pred
