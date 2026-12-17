"""Export the offline (batch) part of serving for the app's 150 sample users.

    python -m models.serve_export

Day 10 rule: fit offline, serve inference. For each sample user this writes their
Stage-1 pool (OpenSearch RRF + Neptune) with the precomputed Stage-2 scores, so the
app only blends (alpha sliders), reranks and explains at request time.

Writes:
  ui_data/ui_candidates.parquet   one row per (user, candidate ad)
  ui_data/serving_config.json     model_version, router weights, offline stage latencies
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

    s1 = json.loads(Path("reports/stage1_test.json").read_text())["latency_ms"]
    cfg = {"model_version": f"capstone-{date.today().isoformat()}-{SERVING}",
           "serving_model": SERVING, "features": feats, "global_ctr": global_ctr,
           "alpha_warm": 1.0, "alpha_cold": 1.0,
           "test_ndcg10": rep["test"][SERVING]["NDCG@10"],
           "offline_latency_ms": {"stage1": s1.get("stage1_total_ms"),
                                  "stage2": rep["latency_ms"].get(SERVING)}}
    (out_dir / "serving_config.json").write_text(json.dumps(cfg, indent=2))
    return {"rows": len(out), "users": int(out.userid.nunique()), **cfg}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/day11")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(run(a.data_dir), indent=2, default=str))


if __name__ == "__main__":
    main()
