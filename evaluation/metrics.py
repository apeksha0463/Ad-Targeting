"""AUC, GAUC, LogLoss and per-user ranking metrics, all against clk."""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score


def evaluate(userid, label, score, ks=(5, 10), seed=0):
    df = pd.DataFrame({"u": np.asarray(userid), "y": np.asarray(label),
                       "s": np.asarray(score, dtype=float)})
    if not np.isfinite(df.s).all():
        raise ValueError("scores contain NaN or inf")
    out = {"AUC": roc_auc_score(df.y, df.s)}
    # LogLoss only means something when scores are probabilities
    out["LogLoss"] = (log_loss(df.y, df.s.clip(1e-7, 1 - 1e-7))
                      if df.s.between(0, 1).all() else np.nan)

    # GAUC: impression-weighted AUC over users with both clicks and non-clicks
    g = df.groupby("u")
    df["rank"] = g.s.rank(method="average")
    agg = df.assign(pos_rank=df["rank"] * df.y).groupby("u").agg(
        n=("y", "size"), pos=("y", "sum"), rs=("pos_rank", "sum"))
    both = agg[(agg.pos > 0) & (agg.pos < agg.n)]
    auc_u = (both.rs - both.pos * (both.pos + 1) / 2) / (both.pos * (both.n - both.pos))
    out["GAUC"] = float(np.average(auc_u, weights=both.n)) if len(both) else np.nan

    # ranking within each user's test impressions; ties broken at random
    df["tie"] = np.random.default_rng(seed).random(len(df))
    df = df.sort_values(["u", "s", "tie"], ascending=[True, False, True])
    df["pos_in_list"] = df.groupby("u").cumcount() + 1
    clicks = df.groupby("u").y.sum()
    clicks = clicks[clicks > 0]
    hits = df[df.y == 1]
    for k in ks:
        top = hits[hits.pos_in_list <= k]
        dcg = (1 / np.log2(top.pos_in_list + 1)).groupby(top.u).sum()
        ideal = np.cumsum(1 / np.log2(np.arange(2, k + 2)))
        idcg = pd.Series(ideal[np.minimum(clicks, k).astype(int) - 1], index=clicks.index)
        out[f"NDCG@{k}"] = float((dcg.reindex(clicks.index, fill_value=0) / idcg).mean())
        out[f"Recall@{k}"] = float((top.groupby("u").size()
                                    .reindex(clicks.index, fill_value=0) / clicks).mean())
    out["MRR"] = float((1 / hits.groupby("u").pos_in_list.min()).mean())
    return {k: float(v) for k, v in out.items()}
