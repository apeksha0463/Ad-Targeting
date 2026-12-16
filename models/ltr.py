"""Stage 2 learning-to-rank stacker (Day 13 "feature stacking" hybrid).

Why: the base rankers (MostPop … FM) are trained on LOGGED impressions, where the
negatives are ads that were shown but not clicked. Stage 2 must instead order the
~135 Stage-1 candidates, most of which were never shown. Day 13 gotcha: "match Stage-2
training negatives to the Stage-1 candidate pool". So this ranker is trained on
Stage-1 POOLS: positives = the user's clicks in the split, negatives = every other
candidate in the same pool.

Data: base rankers fitted on TRAIN; the stacker is fitted on VALIDATION pools
(80% of val users, early stopping on the other 20%); TEST is only scored.
Model: LightGBM LambdaRank (listwise, optimises NDCG@10 directly).
Features (no label leakage; all known at request time):
  Stage 1   rrf_score, pool_rank, bm25_rank, knn_rank, in_rrf, in_graph_cf, in_graph_cold
  history   how often the ad's category / brand appears in the user's behaviour history
  ad        log train impressions, smoothed train CTR, price, is new ad
  user      user seen in train, history length
  rankers   each base ranker's score, min-max normalised within the user's pool
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

STAGE1_FEATS = ["rrf_score", "pool_rank", "bm25_rank", "knn_rank", "in_rrf", "in_graph_cf",
                "in_graph_cold"]


def history_matches(df):
    """Count of the candidate's category / brand in the user's behaviour history."""
    cate = [sum(1 for c in h if c == x) for h, x in zip(df.cate_his, df.cate_id)]
    brand = [0 if b == 0 else sum(1 for v in h if v == b) for h, b in zip(df.brand_his, df.brand)]
    return np.asarray(cate, float), np.asarray(brand, float)


def build_features(cand, rankers, global_ctr):
    """Return (X DataFrame, feature names). `cand` already holds the ranker score columns."""
    X = pd.DataFrame(index=cand.index)
    for c in STAGE1_FEATS:
        X[c] = cand[c].astype(float)
    X["cate_hist_count"], X["brand_hist_count"] = history_matches(cand)
    hl = cand["hist_len"].clip(lower=1).astype(float)
    X["cate_hist_share"] = X["cate_hist_count"] / hl
    X["brand_hist_share"] = X["brand_hist_count"] / hl
    imp = cand["train_impressions"].fillna(0).astype(float)
    clk = cand["train_clicks"].fillna(0).astype(float)
    X["log_train_impressions"] = np.log1p(imp)
    X["smoothed_ctr"] = (clk + 20 * global_ctr) / (imp + 20)
    X["price"] = cand["price"].astype(float)
    X["is_new_ad"] = (imp == 0).astype(float)
    X["user_in_train"] = cand["user_in_train"].astype(float)
    X["hist_len"] = cand["hist_len"].astype(float)
    g = cand.groupby("userid")
    for r in rankers:
        lo, hi = g[r].transform("min"), g[r].transform("max")
        X[f"{r}_norm"] = ((cand[r] - lo) / (hi - lo).replace(0, np.nan)).fillna(0.5)
    return X, list(X.columns)


def _groups(df):
    """LightGBM needs rows grouped by query (user) and the size of each group."""
    order = df.sort_values(["userid", "pool_rank"]).index
    return order, df.loc[order].groupby("userid", sort=False).size().to_numpy()


def fit(val_cand, rankers, global_ctr, seed=42, holdout=0.2):
    import lightgbm as lgb

    X, names = build_features(val_cand, rankers, global_ctr)
    users = val_cand.userid.drop_duplicates().sample(frac=1.0, random_state=seed)
    n_hold = int(len(users) * holdout)
    hold = set(users.iloc[:n_hold])
    tr_mask = ~val_cand.userid.isin(hold)
    parts = {}
    for name, mask in (("train", tr_mask), ("hold", ~tr_mask)):
        sub = val_cand[mask]
        order, groups = _groups(sub)
        parts[name] = (X.loc[order], val_cand.loc[order, "label"].to_numpy(), groups)
    model = lgb.LGBMRanker(objective="lambdarank", n_estimators=600, learning_rate=0.03,
                           num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1)
    Xt, yt, gt = parts["train"]
    Xh, yh, gh = parts["hold"]
    model.fit(Xt, yt, group=gt, eval_set=[(Xh, yh)], eval_group=[gh], eval_at=[10],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    imp = pd.Series(model.booster_.feature_importance("gain"), index=names).sort_values(ascending=False)
    return model, names, {"best_iteration": int(model.best_iteration_ or model.n_estimators),
                          "holdout_users": n_hold, "train_users": int(len(users) - n_hold),
                          "feature_importance_gain": (imp / imp.sum()).round(4).to_dict()}


def predict(model, cand, rankers, global_ctr):
    X, _ = build_features(cand, rankers, global_ctr)
    return model.predict(X, num_iteration=model.best_iteration_)


def latency(model, blocks, rankers, base_models, global_ctr):
    """End-to-end Stage-2 time per user: every ranker score the stacker needs + features
    + LightGBM. Returns p50 / p95 ms."""
    ms = []
    for b in blocks:
        b = b.copy()
        t0 = time.perf_counter()
        for r in rankers:
            b[r] = np.nan_to_num(np.asarray(base_models[r].predict(b), float), nan=-1e9)
        predict(model, b, rankers, global_ctr)
        ms.append((time.perf_counter() - t0) * 1000)
    return {"p50": round(float(np.percentile(ms, 50)), 2), "p95": round(float(np.percentile(ms, 95)), 2)}
