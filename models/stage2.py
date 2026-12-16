"""Stage 2 heavy ranking + hybrid router on the Stage-1 candidate pools (Day 13).

    python -m models.stage2                  # needs data/day11 + data/stage1/{val,test}_candidates.parquet

1. Fit every ranker on TRAIN only (each tunes its own settings on VAL):
   MostPop, TF-IDF content, ItemKNN, UserKNN, SVD, BPR (implicit, Day 6), FM, ColdStart.
2. Score each user's Stage-1 pool (~100-170 candidates: RRF top 100 + Neptune graph).
3. Hybrid router (switching hybrid, Day 7 / Day 13), weights tuned on VAL:
     warm user & warm ad : a * minmax(best warm ranker) + (1 - a) * minmax(stage-1 score)
     new user OR new ad  : c * minmax(ColdStart)       + (1 - c) * minmax(stage-1 score)
   Scores are min-max normalised per user before blending (never raw scores), and
   no candidate ever gets NaN or is dropped (zero-failure contract).
4. End-to-end metrics on TEST (missed clicks count as misses): NDCG@10, MAP@10,
   HitRate@10, Recall@10, MRR, Coverage@10, Gini@10; Stage-1 order is the baseline.
5. Latency: per-user scoring time of each ranker on its ~100 candidates (p50 / p95).

Writes reports/stage2_results.json, reports/stage2_results.md and
data/stage2/test_ranked.parquet (final top-10 per user, used by Stage 3 / the app).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import coverage_gini, evaluate_lists
from models import baselines, cf, coldstart, common, fm, ltr

LOGGER = logging.getLogger("models.stage2")
USER_COLS = ["userid", "cms_segid", "cms_group_id", "final_gender_code", "age_level",
             "pvalue_level", "shopping_level", "occupation", "new_user_class_level",
             "btag_his", "cate_his", "brand_his", "hist_len", "pid", "btag"]
AD_COLS = ["adgroup_id", "cate_id", "campaign_id", "customer", "brand", "price",
           "train_impressions", "train_clicks"]

RANKERS = ["mostpop", "tfidf", "itemknn", "userknn", "svd", "bpr", "fm", "coldstart"]
# Stage-2 stackers (models/ltr.py): which base-ranker scores each one may use
LTR_SETS = {"ltr_full": RANKERS,
            "ltr_lean": ["mostpop", "itemknn", "bpr"],
            "ltr_nomodel": []}
GRID = np.round(np.linspace(0, 1, 11), 2)


def candidate_frame(pool, split_df, ads):
    """Pool rows + the user's features at their first row in the split + ad metadata."""
    first = split_df.sort_values("event_idx").drop_duplicates("userid", keep="first")[USER_COLS]
    out = (pool.merge(first, on="userid", how="left")
           .merge(ads[AD_COLS], on="adgroup_id", how="left"))
    out["clk"] = out["label"]                 # target for metrics only, never a feature
    return out


def fit_all(train, val, seed, only=None):
    t = {}
    want = set(only or RANKERS)

    def timed(name, fn):
        if name in want:
            t0 = time.time()
            t[name] = fn()
            LOGGER.info("fitted %s in %.1fs", name, time.time() - t0)

    timed("mostpop", lambda: baselines.fit_mostpop(train, valid_df=val))
    timed("tfidf", lambda: baselines.fit_tfidf(train, valid_df=val))
    timed("itemknn", lambda: cf.fit_itemknn(train, valid_df=val, seed=seed))
    timed("userknn", lambda: cf.fit_userknn(train, valid_df=val, seed=seed))
    timed("svd", lambda: cf.fit_svd(train, valid_df=val, seed=seed))
    timed("bpr", lambda: cf.fit_bpr(train, valid_df=val, seed=seed))
    timed("fm", lambda: fm.train_fm(train, valid_df=val, seed=seed))
    timed("coldstart", lambda: coldstart.fit_coldstart(train))
    return t


def _minmax_by_user(df, col):
    g = df.groupby("userid")[col]
    lo, hi = g.transform("min"), g.transform("max")
    span = (hi - lo).replace(0, np.nan)
    return ((df[col] - lo) / span).fillna(0.5)          # flat list -> neutral 0.5, never NaN


def ranked_lists(df, score_col, k=10):
    top = df.sort_values(["userid", score_col, "pool_rank"], ascending=[True, False, True])
    return top.groupby("userid").adgroup_id.apply(lambda s: s.head(k).tolist()).to_dict()


def add_router(df, warm_model, a, c):
    s1 = _minmax_by_user(df, "stage1_score")
    warm = _minmax_by_user(df, warm_model)
    cold = _minmax_by_user(df, "coldstart")
    df["router"] = np.where(df.is_warm, a * warm + (1 - a) * s1, c * cold + (1 - c) * s1)
    return df


def score_pool(models, cand):
    for name, m in models.items():
        cand[name] = np.nan_to_num(np.asarray(m.predict(cand), dtype=float), nan=-1e9)
    return cand


def latency(models, cand, n_users=300, seed=42):
    users = cand.userid.drop_duplicates().sample(min(n_users, cand.userid.nunique()),
                                                 random_state=seed)
    blocks = [cand[cand.userid == u] for u in users]
    out = {}
    for name, m in models.items():
        ms = []
        for b in blocks:
            t0 = time.perf_counter()
            m.predict(b)
            ms.append((time.perf_counter() - t0) * 1000)
        out[name] = {"p50": round(float(np.percentile(ms, 50)), 2),
                     "p95": round(float(np.percentile(ms, 95)), 2),
                     "candidates_per_user": round(float(np.mean([len(b) for b in blocks])), 1)}
    # router on top of precomputed ranker scores (what Stage 2 adds per request)
    ms = []
    for b in blocks:
        t0 = time.perf_counter()
        add_router(b.copy(), "fm", 0.5, 0.5)
        ms.append((time.perf_counter() - t0) * 1000)
    out["router_blend"] = {"p50": round(float(np.percentile(ms, 50)), 2),
                           "p95": round(float(np.percentile(ms, 95)), 2)}
    return out


MODEL_CACHE = Path("data/stage2/models.pkl")


def load_or_fit(train, val, seed, only=None, refit=False):
    """Fit once (offline), reuse afterwards: Day 10 'never train on request'."""
    import pickle

    if MODEL_CACHE.exists() and not refit:
        models = pickle.loads(MODEL_CACHE.read_bytes())
        if only:
            models = {k: v for k, v in models.items() if k in set(only)}
        LOGGER.info("loaded %s from %s", sorted(models), MODEL_CACHE)
        return models
    models = fit_all(train, val, seed, only)
    MODEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    MODEL_CACHE.write_bytes(pickle.dumps(models))
    return models


def run(data_dir="data/day11", stage1_dir="data/stage1", seed=42, only=None, refit=False,
        fit_only=False):
    d = Path(data_dir)
    common.set_seed(seed)
    train = pd.read_parquet(d / "train.parquet")
    val = pd.read_parquet(d / "val.parquet")
    models = load_or_fit(train, val, seed, only, refit)
    if fit_only:
        return {"fitted": sorted(models)}
    test = pd.read_parquet(d / "test.parquet")
    ads = pd.read_parquet(d / "ads.parquet")

    train_users, train_ads = set(train.userid), set(train.adgroup_id)
    global_ctr = float(train.clk.mean())
    frames, truth = {}, {}
    for split, df in (("val", val), ("test", test)):
        pool = pd.read_parquet(Path(stage1_dir) / f"{split}_candidates.parquet")
        pool["stage1_score"] = 1.0 / (60 + pool["pool_rank"])      # Stage-1 order as a score
        cand = candidate_frame(pool, df, ads)
        cand["user_in_train"] = cand.userid.isin(train_users)
        cand["is_warm"] = cand.user_in_train & cand.adgroup_id.isin(train_ads)
        frames[split] = score_pool(models, cand)
        users = set(pool.userid)
        truth[split] = (df[(df.clk == 1) & df.userid.isin(users)]
                        .groupby("userid").adgroup_id.agg(set).to_dict())

    # pick the warm ranker and the router weights on VAL only
    v = frames["val"]
    val_scores = {m: evaluate_lists(ranked_lists(v, m), truth["val"])["NDCG@10"]
                  for m in models if m != "coldstart"}
    warm_model = max(val_scores, key=val_scores.get)
    best = (-1, None, None)
    for a in GRID:
        for c in GRID:
            nd = evaluate_lists(ranked_lists(add_router(v, warm_model, a, c), "router"),
                                truth["val"])["NDCG@10"]
            if nd > best[0]:
                best = (nd, float(a), float(c))
    _, a, c = best
    LOGGER.info("router: warm model=%s a=%.2f c=%.2f (val NDCG@10 %.4f)", warm_model, a, c, best[0])

    # Stage-2 stackers trained on VALIDATION pools (negatives = Stage-1 candidates)
    ltr_info, ltr_models = {}, {}
    for name, feats in LTR_SETS.items():
        feats = [f for f in feats if f in models]
        m, _, info = ltr.fit(frames["val"], feats, global_ctr, seed=seed)
        frames["test"][name] = ltr.predict(m, frames["test"], feats, global_ctr)
        ltr_models[name] = (m, feats)
        ltr_info[name] = info
        LOGGER.info("%s: %d trees, top features %s", name, info["best_iteration"],
                    list(info["feature_importance_gain"])[:5])

    t = add_router(frames["test"], warm_model, a, c)
    n_catalog = len(ads)
    results = {}
    for name in ["stage1_order", *models, "router", *LTR_SETS]:
        col = "stage1_score" if name == "stage1_order" else name
        lists = ranked_lists(t, col)
        results[name] = {**evaluate_lists(lists, truth["test"]), **coverage_gini(lists, n_catalog)}
    base = results["stage1_order"]["NDCG@10"]
    for r in results.values():
        r["NDCG_lift_vs_stage1"] = r["NDCG@10"] - base

    lat = latency(models, t)
    users = t.userid.drop_duplicates().sample(min(300, t.userid.nunique()), random_state=seed)
    blocks = [t[t.userid == u].drop(columns=[c for c in models if c in t.columns]) for u in users]
    for name, (m, feats) in ltr_models.items():
        lat[name] = ltr.latency(m, blocks, feats, models, global_ctr)
    out_rank = t.sort_values(["userid", "ltr_full"], ascending=[True, False]).groupby("userid").head(10)
    Path("data/stage2").mkdir(parents=True, exist_ok=True)
    out_rank[["userid", "adgroup_id", "router", *LTR_SETS, "is_warm", "label", warm_model,
              "coldstart", "stage1_score"]].to_parquet("data/stage2/test_ranked.parquet", index=False)
    import pickle
    Path("data/stage2/ltr.pkl").write_bytes(pickle.dumps(ltr_models))
    report = {"seed": seed, "warm_model": warm_model, "alpha_warm": a, "alpha_cold": c,
              "val_ndcg10_by_model": val_scores, "test": results, "latency_ms": lat,
              "test_users": len(truth["test"]), "ltr": ltr_info,
              "warm_share_of_candidates": round(float(t.is_warm.mean()), 4)}
    write(report)
    return report


def write(rep, out="reports"):
    Path(out).mkdir(exist_ok=True)
    Path(out, "stage2_results.json").write_text(json.dumps(rep, indent=2))
    cols = ["NDCG@10", "MAP@10", "HitRate@10", "Recall@10", "MRR", "Coverage@10", "Gini@10"]
    lines = ["# Stage 2 ranking results (test, end-to-end)", "",
             f"{rep['test_users']:,} test users with a click; each ranks its Stage-1 pool. "
             "Clicks Stage 1 missed count as misses. Router: warm ranker "
             f"`{rep['warm_model']}` (a = {rep['alpha_warm']}), cold users/ads `coldstart` "
             f"(c = {rep['alpha_cold']}); weights tuned on validation. Seed {rep['seed']}.", "",
             "| model | " + " | ".join(cols) + " | ΔNDCG vs Stage 1 | p50 ms | p95 ms |",
             "|---|" + "---|" * (len(cols) + 3)]
    for name, r in rep["test"].items():
        l = rep["latency_ms"].get(name, rep["latency_ms"]["router_blend"] if name == "router" else {})
        if name.startswith("ltr"):
            name = f"**{name}**"
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.4f}" for c in cols)
                     + f" | {r['NDCG_lift_vs_stage1']:+.4f} | {l.get('p50', '-')} | {l.get('p95', '-')} |")
    lines += ["", "Latency = time to score one user's candidate list (Stage 2 only). `router` = "
              "blending on top of precomputed ranker scores. `ltr_*` = LightGBM LambdaRank stackers "
              "trained on validation Stage-1 pools; their latency includes computing every base-ranker "
              "score they use (`ltr_full`: all 8, `ltr_lean`: MostPop + ItemKNN + BPR, "
              "`ltr_nomodel`: none, only Stage-1 / history / popularity features).", ""]
    for name, info in rep.get("ltr", {}).items():
        top = ", ".join(f"{k} {v:.0%}" for k, v in list(info["feature_importance_gain"].items())[:6])
        lines.append(f"- `{name}`: {info['best_iteration']} trees; top features by gain: {top}")
    lines.append("")
    Path(out, "stage2_results.md").write_text("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/day11")
    ap.add_argument("--stage1-dir", default="data/stage1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", nargs="*", default=None, help="subset of rankers (coldstart always needed)")
    ap.add_argument("--refit", action="store_true", help="ignore data/stage2/models.pkl")
    ap.add_argument("--fit-only", action="store_true", help="fit and cache the rankers, then stop")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    only = a.only if a.only is None else sorted(set(a.only) | {"coldstart"})
    rep = run(a.data_dir, a.stage1_dir, a.seed, only, a.refit, a.fit_only)
    if a.fit_only:
        print(rep)
        return rep
    print(Path("reports/stage2_results.md").read_text())
    return rep


if __name__ == "__main__":
    main()
