"""Stage 1 candidate generation on the capstone data: OpenSearch + Neptune.

    python -m retrieval.stage1 --split test            # all test users with a click
    python -m retrieval.stage1 --split val --max-users 2000

For each user (query built from their history at their FIRST impression in the
split, so nothing from inside the split leaks into the query):

  bm25      OpenSearch BM25 on ad_text                       top 100
  knn       OpenSearch HNSW, user vector = mean embedding of the user's own
            training ads (category profile for new users)      top 100
  rrf       weighted RRF of bm25 + 0.5 * knn (k = 60, tuned)  top 100
  graph_cf  Neptune 3-hop collaborative ads (fan-out cap 25)  top 50
  graph_cold Neptune cold-start ads via category              top 20
  pool      rrf ∪ graph_cf ∪ graph_cold  -> Stage 2 input

Writes data/stage1/<split>_candidates.parquet and reports/stage1_<split>.json
(Recall@100 per channel, cold-ad recall, latency p50/p95 per channel).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import candidates as cand
from . import hybrid, settings
from .neptune_export import parse_vid, vid

DEPTH = 100
GRAPH_CF_K = 50
GRAPH_COLD_K = 20


def _pct(xs, q):
    return round(float(np.percentile(xs, q)), 1) if len(xs) else None


def first_rows(df):
    """Each user's earliest row in the split (history known before the split started)."""
    return df.sort_values("event_idx").drop_duplicates("userid", keep="first").set_index("userid")


def graph_lists(g, userid, fanout=15):
    from . import graph_recs

    u = vid("user", userid)
    if not g.V(u).hasNext():
        return [], [], 0.0, 0.0
    t0 = time.perf_counter()
    cf, _, _ = graph_recs.three_hop_cf(g, u, fanout=fanout, top_k=GRAPH_CF_K)
    t1 = time.perf_counter()
    cold, _, _ = graph_recs.kg_cold_start(g, u, top_k=GRAPH_COLD_K, with_paths=False)
    t2 = time.perf_counter()
    return (cf.adgroup_id.tolist() if len(cf) else [], cold.adgroup_id.tolist() if len(cold) else [],
            (t1 - t0) * 1000, (t2 - t1) * 1000)


def run(data_dir, split, index, max_users=None, seed=42, use_graph=True, out_dir="data/stage1",
        users=None, tag=None):
    d = Path(data_dir)
    df = pd.read_parquet(d / f"{split}.parquet",
                         columns=["userid", "adgroup_id", "clk", "event_idx", "cate_his", "brand_his"])
    ads = pd.read_parquet(d / "ads.parquet", columns=["adgroup_id", "cate_id", "embedding", "in_train"])
    cold_ads = set(ads.loc[~ads.in_train, "adgroup_id"])
    clicked = df[df.clk == 1].groupby("userid").adgroup_id.agg(set)
    if users is None:                      # default: every user with a click in the split
        users = clicked.index.to_series()
        if max_users and len(users) > max_users:
            users = users.sample(max_users, random_state=seed)
    else:
        users = pd.Series(sorted(set(users)))
    first = first_rows(df[df.userid.isin(users)])
    cvec = cand.category_vectors(ads)
    train = pd.read_parquet(d / "train.parquet", columns=["userid", "adgroup_id", "clk", "event_idx"])
    hvec = cand.history_vectors(train, ads, users)      # train-only: no leakage

    client = settings.opensearch_client()
    g = conn = None
    if use_graph:
        g, conn = settings.gremlin_traversal()

    from concurrent.futures import ThreadPoolExecutor

    pool_ex = ThreadPoolExecutor(max_workers=1)
    _search = hybrid.search

    def timed_search(*args):
        out = _search(*args)
        out["_t_done"] = time.perf_counter()
        return out

    hybrid_search_timed = timed_search
    rows, lat = [], {k: [] for k in ("opensearch_ms", "opensearch_took_ms", "graph_cf_ms",
                                     "graph_cold_ms", "stage1_total_ms")}
    hits = {k: [] for k in ("bm25", "knn", "rrf", "graph_cf", "graph_cold", "pool")}
    cold_hits, n_cold_truth, degraded = 0, 0, 0
    try:
        for n, u in enumerate(users, 1):
            r = first.loc[u]
            t0 = time.perf_counter()
            text, cc = cand.user_query(r.cate_his, r.brand_his)
            vec = hvec.get(u)
            if vec is None:                                  # new user: category profile
                vec = cand.user_vector(cc, cvec)
            # OpenSearch and Neptune in parallel (Day 10: parallel Stage-1 channels)
            fut = pool_ex.submit(hybrid_search_timed, client, index, text or None, vec, DEPTH, DEPTH)
            try:
                gcf, gcold, ms_cf, ms_cold = graph_lists(g, u) if use_graph else ([], [], 0.0, 0.0)
            except Exception:  # noqa: BLE001 - Day 10: degrade to OpenSearch-only, never fail
                gcf, gcold, ms_cf, ms_cold = [], [], 0.0, 0.0
                degraded += 1
            res = fut.result()
            t1 = res.pop("_t_done")
            fused = res["fused"]
            total = (time.perf_counter() - t0) * 1000
            lat["opensearch_ms"].append((t1 - t0) * 1000)
            lat["opensearch_took_ms"].append(res["took_ms"])
            lat["graph_cf_ms"].append(ms_cf)
            lat["graph_cold_ms"].append(ms_cold)
            lat["stage1_total_ms"].append(total)

            lists = {"bm25": [int(a) for a in res["bm25"]], "knn": [int(a) for a in res["knn"]],
                     "rrf": [int(a) for a, _, _ in fused], "graph_cf": gcf, "graph_cold": gcold}
            lists["pool"] = list(dict.fromkeys(lists["rrf"] + gcf + gcold))
            truth = clicked.get(u, set())
            for k, lst in lists.items():
                if truth:
                    hits[k].append(len(truth & set(lst[:DEPTH] if k != "pool" else lst)) / len(truth))
            ct = truth & cold_ads
            n_cold_truth += len(ct)
            cold_hits += len(ct & set(lists["pool"]))

            rrf_score = {int(a): s for a, s, _ in fused}
            for rank, a in enumerate(lists["pool"], 1):
                rows.append({"userid": int(u), "adgroup_id": int(a), "pool_rank": rank,
                             "rrf_score": rrf_score.get(a, 0.0),
                             "in_rrf": a in rrf_score, "in_graph_cf": a in gcf,
                             "in_graph_cold": a in gcold,
                             "bm25_rank": lists["bm25"].index(a) + 1 if a in lists["bm25"] else 0,
                             "knn_rank": lists["knn"].index(a) + 1 if a in lists["knn"] else 0,
                             "label": int(a in truth)})
            if n % 500 == 0:
                print(f"{n}/{len(users)} users | recall@100 rrf={np.mean(hits['rrf']):.3f} "
                      f"pool={np.mean(hits['pool']):.3f} | p95 stage1={_pct(lat['stage1_total_ms'], 95)} ms",
                      flush=True)
    finally:
        if conn is not None:
            conn.close()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pool = pd.DataFrame(rows)
    name = tag or split
    pool.to_parquet(out / f"{name}_candidates.parquet", index=False)
    report = {
        "split": split, "users": int(len(users)), "index": index, "graph": use_graph,
        "pool_size_mean": round(float(pool.groupby("userid").size().mean()), 1),
        "users_with_click": int(len(hits["pool"])),
        "recall@100": {k: round(float(np.mean(v)), 4) if v else None for k, v in hits.items()},
        "degraded_users": degraded,
        "cold_ad_clicks": n_cold_truth,
        "cold_ad_recall_in_pool": round(cold_hits / n_cold_truth, 4) if n_cold_truth else None,
        "random_recall@100": round(DEPTH / len(ads), 5),
        "latency_ms": {k: {"p50": _pct(v, 50), "p95": _pct(v, 95), "mean": round(float(np.mean(v)), 1)}
                       for k, v in lat.items() if len(v)},
    }
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/stage1_{name}.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/day11")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--index", default=settings.opensearch_index())
    ap.add_argument("--max-users", type=int, default=None)
    ap.add_argument("--no-graph", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(run(a.data_dir, a.split, a.index, a.max_users, use_graph=not a.no_graph),
                     indent=2))


if __name__ == "__main__":
    main()
