"""Export the offline (batch) part of serving for the app.

    python -m models.serve_export --all-users   # EVERY user + EVERY ad (what the app serves)
    python -m models.serve_export               # the 150-user sample (tests, trade-off study)

Day 10 rule: fit offline, serve inference. For each user this writes their Stage-1 pool
(OpenSearch RRF + Neptune) with the precomputed Stage-2 scores, so the app only blends
(alpha sliders), reranks and explains at request time.

Writes (--all-users; 53,422 users, 257,671 ads on the capstone data):
  ui_data/ad_catalog.parquet        every ad in the catalog
  ui_data/serve_users.parquet       one row per user: latest history, user_in_train
  ui_data/serve_candidates.parquet  one row per (user, candidate ad), sorted by userid
  ui_data/serve_kg_paths.parquet    Gremlin .path() of each graph cold-start candidate
Writes (sample):
  ui_data/ui_candidates.parquet     one row per (sample user, candidate ad)
  ui_data/serving_config.json       model_version, router weights, offline stage latencies
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from models import ltr, stage2
from models.lgb_io import save_booster

LOGGER = logging.getLogger("models.serve_export")
SERVING = "ltr_nomodel"

AD_COLS = ["adgroup_id", "ad_text", "cate_id", "brand", "customer", "price", "price_tier",
           "train_impressions", "train_clicks", "in_train"]


def graph_paths(users, k=20):
    """Gremlin .path() for each user's cold-start graph candidates (explanations)."""
    from retrieval import graph_recs, settings
    from retrieval.neptune_export import vid

    out = {}
    try:
        g, conn = settings.gremlin_traversal()
    except Exception:  # noqa: BLE001 - graph optional
        return out
    try:
        for u in users:
            df, _, _ = graph_recs.kg_cold_start(g, vid("user", u), top_k=k, with_paths=True)
            for r in df.itertuples():
                out[(int(u), int(r.adgroup_id))] = r.path
    finally:
        conn.close()
    return out


CATALOG_COLS = ["adgroup_id", "ad_text", "cate_id", "brand", "customer", "price", "price_tier",
                "train_impressions", "train_clicks", "in_train"]


def export_catalog(ads, out_dir="ui_data"):
    """The FULL ad catalog for the app (every ad Stage 1 can retrieve: train ads + new ads).

    The embedding column is left out (it lives in OpenSearch), so the file stays small.
    """
    cat = ads[CATALOG_COLS].copy()
    for c in ("adgroup_id", "cate_id", "brand", "customer", "train_impressions", "train_clicks"):
        cat[c] = pd.to_numeric(cat[c], downcast="integer")
    cat["price_tier"] = cat["price_tier"].astype("category")
    path = Path(out_dir) / "ad_catalog.parquet"
    cat.to_parquet(path, index=False, compression="zstd")
    return {"ads": len(cat), "cold_ads": int((~cat.in_train.astype(bool)).sum()), "path": str(path)}


def run(data_dir="data/day11", pool_path="data/stage1/ui_candidates.parquet", out_dir="ui_data"):
    d = Path(data_dir)
    rep = json.loads(Path("reports/stage2_results.json").read_text())
    test = pd.read_parquet(d / "test.parquet")
    train_users = set(pd.read_parquet(d / "train.parquet", columns=["userid"]).userid)
    ads = pd.read_parquet(d / "ads.parquet")

    pool = pd.read_parquet(pool_path)
    pool["stage1_score"] = 1.0 / (60 + pool["pool_rank"])
    cand = stage2.candidate_frame(pool, test, ads)
    cand["user_in_train"] = cand.userid.isin(train_users)
    # serving ranker: LightGBM stacker without base-ranker features (Stage-2 p95 ~7 ms)
    ltr_models = pickle.loads(Path("data/stage2/ltr.pkl").read_bytes())
    booster, feats = ltr_models[SERVING][0], ltr_models[SERVING][1]
    global_ctr = float(pd.read_parquet(d / "train.parquet", columns=["clk"]).clk.mean())
    cand["model_score"] = ltr.predict(booster, cand, feats, global_ctr)
    save_booster(booster, Path(out_dir) / "ltr_serving.txt")   # LF endings on every OS
    cand["is_warm"] = cand.user_in_train & cand.adgroup_id.isin(set(ads.loc[ads.in_train, "adgroup_id"]))
    paths = graph_paths(sorted(cand.loc[cand.in_graph_cold, "userid"].unique()))
    cand["kg_path"] = [paths.get((int(u), int(a)), "") for u, a in zip(cand.userid, cand.adgroup_id)]

    keep = ["userid", "adgroup_id", "pool_rank", "stage1_score", "rrf_score", "model_score",
            "is_warm", "user_in_train", "in_rrf", "in_graph_cf", "in_graph_cold", "bm25_rank",
            "knn_rank", "label", "kg_path"]
    out = cand[keep].merge(ads[AD_COLS], on="adgroup_id", how="left")
    out_dir = Path(out_dir)
    out.to_parquet(out_dir / "ui_candidates.parquet", index=False)
    export_catalog(ads, out_dir)

    s1 = json.loads(Path("reports/stage1_test.json").read_text())["latency_ms"]
    cfg = {"model_version": f"capstone-{date.today().isoformat()}-{SERVING}",
           "serving_model": SERVING, "features": feats, "global_ctr": global_ctr,
           "alpha_warm": 1.0, "alpha_cold": 1.0,
           "test_ndcg10": rep["test"][SERVING]["NDCG@10"],
           "offline_latency_ms": {"stage1": s1.get("stage1_total_ms"),
                                  "stage2": rep["latency_ms"].get(SERVING)}}
    (out_dir / "serving_config.json").write_text(json.dumps(cfg, indent=2))
    return {"rows": len(out), "users": int(out.userid.nunique()), **cfg}


# ------------------------------------------------------------ every user (no sample)
SERVE_USER_COLS = ["userid", "event_idx", "age_level", "final_gender_code", "hist_len",
                   "cate_his", "brand_his", "user_in_train"]
SERVE_COLS = {"userid": "int32", "adgroup_id": "int32", "pool_rank": "int16", "rrf_score": "float32",
              "model_score": "float32", "is_warm": "bool", "in_rrf": "bool", "in_graph_cf": "bool",
              "in_graph_cold": "bool", "bm25_rank": "int16", "knn_rank": "int16", "label": "int8"}


def serving_rows(data_dir="data/day11"):
    """One row per user in the whole capstone dataset (train + val + test): the user's LATEST
    event, so the history used for serving is the most recent one. clk is zeroed: at serving
    time there is no ground truth. Written to <data_dir>/serve.parquet for retrieval.stage1."""
    d = Path(data_dir)
    parts = [pd.read_parquet(d / f"{s}.parquet") for s in ("train", "val", "test")]
    cols = [c for c in parts[0].columns if all(c in p.columns for p in parts)]
    rows = (pd.concat([p[cols] for p in parts], ignore_index=True)
            .sort_values("event_idx").drop_duplicates("userid", keep="last"))
    train_users = set(parts[0].userid)
    rows = rows.assign(clk=0, user_in_train=rows.userid.isin(train_users)).reset_index(drop=True)
    rows.to_parquet(d / "serve.parquet", index=False)
    return rows


def run_all_users(data_dir="data/day11", out_dir="ui_data", chunk=5000, use_graph=True):
    """Stage 1 + Stage 2 (+ graph explanations) for EVERY user, in resumable chunks.

    Writes:
      ui_data/serve_users.parquet       one row per user (latest history), 53k users
      ui_data/serve_candidates.parquet  one row per (user, candidate ad), sorted by userid
      ui_data/serve_kg_paths.parquet    Gremlin .path() of graph cold-start candidates
    label = 1 if the user clicked that ad on the test day (shown in evaluator mode only).
    """
    from retrieval import settings, stage1

    d, out_dir = Path(data_dir), Path(out_dir)
    rows = serving_rows(data_dir)
    users = rows.userid.sort_values().tolist()
    ads = pd.read_parquet(d / "ads.parquet")
    test = pd.read_parquet(d / "test.parquet", columns=["userid", "adgroup_id", "clk"])
    test_clicks = set(zip(test.loc[test.clk == 1, "userid"], test.loc[test.clk == 1, "adgroup_id"]))
    ltr_models = pickle.loads(Path("data/stage2/ltr.pkl").read_bytes())
    booster, feats = ltr_models[SERVING][0], ltr_models[SERVING][1]
    global_ctr = float(pd.read_parquet(d / "train.parquet", columns=["clk"]).clk.mean())
    warm_ads = set(ads.loc[ads.in_train, "adgroup_id"])
    train_users = set(rows.loc[rows.user_in_train, "userid"])
    index = settings.opensearch_index()

    frames, path_rows = [], []
    for i in range(0, len(users), chunk):
        tag = f"serve_{i // chunk:02d}"
        pool_file = Path("data/stage1") / f"{tag}_candidates.parquet"
        if not pool_file.exists():                       # resumable: skip finished chunks
            stage1.run(data_dir, "serve", index, users=users[i:i + chunk], tag=tag, use_graph=use_graph)
            Path(f"reports/stage1_{tag}.json").unlink(missing_ok=True)   # no ground truth here
        pool = pd.read_parquet(pool_file)
        cand = stage2.candidate_frame(pool, rows, ads)
        cand["user_in_train"] = cand.userid.isin(train_users)
        cand["model_score"] = ltr.predict(booster, cand, feats, global_ctr)
        cand["is_warm"] = cand.user_in_train & cand.adgroup_id.isin(warm_ads)
        cand["label"] = [int((u, a) in test_clicks) for u, a in zip(cand.userid, cand.adgroup_id)]
        frames.append(cand[list(SERVE_COLS)].astype(SERVE_COLS))
        if use_graph:
            paths = graph_paths(sorted(cand.loc[cand.in_graph_cold, "userid"].unique()))
            path_rows += [(u, a, p) for (u, a), p in paths.items() if p]
        LOGGER.info("chunk %s: %d users, %d candidates", tag, pool.userid.nunique(), len(cand))

    out = pd.concat(frames, ignore_index=True).sort_values(["userid", "pool_rank"], kind="stable")
    out.to_parquet(out_dir / "serve_candidates.parquet", index=False, compression="zstd",
                   row_group_size=20_000)     # ~130 users per group: the app reads one group per request
    pd.DataFrame(path_rows, columns=["userid", "adgroup_id", "kg_path"]).astype(
        {"userid": "int32", "adgroup_id": "int32"}).to_parquet(
        out_dir / "serve_kg_paths.parquet", index=False, compression="zstd")
    users_out = rows[SERVE_USER_COLS].copy()
    users_out["userid"] = users_out.userid.astype("int32")
    users_out.to_parquet(out_dir / "serve_users.parquet", index=False, compression="zstd")
    export_catalog(ads, out_dir)
    return {"users": int(out.userid.nunique()), "candidates": len(out),
            "pool_size_mean": round(len(out) / max(1, out.userid.nunique()), 1),
            "kg_paths": len(path_rows), "catalog_ads": len(ads)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/day11")
    ap.add_argument("--all-users", action="store_true",
                    help="serve every user of the dataset (Stage 1 + 2 for all users, chunked)")
    ap.add_argument("--chunk", type=int, default=5000)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    res = run_all_users(a.data_dir, chunk=a.chunk) if a.all_users else run(a.data_dir)
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
