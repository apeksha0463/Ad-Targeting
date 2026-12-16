"""AUC, LogLoss and per-user ranking metrics, all against clk.

Ranking metrics are computed inside each user's candidate list and averaged
over users with at least one click (Day 12 / Day 13 metric set):
NDCG@k, Recall@k, HitRate@k, MAP@k, MRR.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score


def evaluate(userid, label, score, ks=(5, 10), seed=0):
    df = pd.DataFrame({"u": np.asarray(userid), "y": np.asarray(label),
                       "s": np.asarray(score, dtype=float)})
    if not np.isfinite(df.s).all():
        raise ValueError("scores contain NaN or inf")
    out = {"AUC": roc_auc_score(df.y, df.s) if df.y.nunique() == 2 else np.nan}
    # LogLoss only means something when scores are probabilities
    out["LogLoss"] = (log_loss(df.y, df.s.clip(1e-7, 1 - 1e-7))
                      if df.s.between(0, 1).all() and df.y.nunique() == 2 else np.nan)

    # ranking within each user's list; ties broken at random (seeded)
    df["tie"] = np.random.default_rng(seed).random(len(df))
    df = df.sort_values(["u", "s", "tie"], ascending=[True, False, True])
    df["pos_in_list"] = df.groupby("u").cumcount() + 1
    clicks = df.groupby("u").y.sum()
    clicks = clicks[clicks > 0]
    hits = df[df.y == 1].copy()
    # rank of each hit among the user's hits (1st click found, 2nd, ...) for MAP
    hits["hit_no"] = hits.groupby("u").cumcount() + 1
    for k in ks:
        top = hits[hits.pos_in_list <= k]
        dcg = (1 / np.log2(top.pos_in_list + 1)).groupby(top.u).sum()
        ideal = np.cumsum(1 / np.log2(np.arange(2, k + 2)))
        idcg = pd.Series(ideal[np.minimum(clicks, k).astype(int) - 1], index=clicks.index)
        n_top = top.groupby("u").size().reindex(clicks.index, fill_value=0)
        out[f"NDCG@{k}"] = float((dcg.reindex(clicks.index, fill_value=0) / idcg).mean())
        out[f"Recall@{k}"] = float((n_top / clicks).mean())
        out[f"HitRate@{k}"] = float((n_top > 0).mean())
        ap = (top.hit_no / top.pos_in_list).groupby(top.u).sum()
        out[f"MAP@{k}"] = float((ap.reindex(clicks.index, fill_value=0)
                                 / np.minimum(clicks, k)).mean())
    out["MRR"] = float((1 / hits.groupby("u").pos_in_list.min()).mean())
    return {k: float(v) for k, v in out.items()}


def evaluate_lists(ranked, truth, k=10):
    """End-to-end top-k metrics for ranked candidate lists.

    ranked: {userid: [adgroup_id, ...]} in final order (only the top k is used)
    truth:  {userid: set of clicked adgroup_ids} (ALL the user's clicks in the split)

    Clicks that Stage 1 never retrieved count as misses, so these numbers are the
    whole funnel's, not "given retrieval". Averaged over every user in `truth`.
    """
    ideal = np.cumsum(1 / np.log2(np.arange(2, k + 2)))
    nd, ap, hr, rr, rc = [], [], [], [], []
    for u, pos in truth.items():
        lst = list(ranked.get(u, []))[:k]
        flags = np.array([a in pos for a in lst], dtype=bool)
        n_rel = min(len(pos), k)
        ranks = np.flatnonzero(flags) + 1
        nd.append(float((1 / np.log2(ranks + 1)).sum() / ideal[n_rel - 1]) if len(ranks) else 0.0)
        ap.append(float((np.arange(1, len(ranks) + 1) / ranks).sum() / n_rel) if len(ranks) else 0.0)
        hr.append(float(len(ranks) > 0))
        rr.append(float(1 / ranks[0]) if len(ranks) else 0.0)
        rc.append(len(ranks) / len(pos))
    return {f"NDCG@{k}": float(np.mean(nd)), f"MAP@{k}": float(np.mean(ap)),
            f"HitRate@{k}": float(np.mean(hr)), f"Recall@{k}": float(np.mean(rc)),
            "MRR": float(np.mean(rr)), "users": len(truth)}


def coverage_gini(ranked, catalog_size, k=10):
    """Catalog coverage of the top-k lists and Gini of their exposure (Day 5 / Day 12)."""
    from collections import Counter

    c = Counter(a for lst in ranked.values() for a in list(lst)[:k])
    x = np.sort(np.array(list(c.values()), dtype=float))
    n = len(x)
    gini = float((n + 1 - 2 * (np.cumsum(x) / x.sum()).sum()) / n) if n else 0.0
    return {f"Coverage@{k}": len(c) / catalog_size, f"Gini@{k}": gini}
