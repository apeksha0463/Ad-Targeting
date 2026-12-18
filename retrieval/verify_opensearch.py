"""Live OpenSearch proof: _count and a hybrid BM25 + vector query under 20 ms.

    python -m retrieval.verify_opensearch [--ads data/day11/ads.parquet]

Works without the data/ folder too (e.g. a laptop with only the app): the probe ad is
then read from the index itself.

Takes one indexed ad as the probe, queries with its ad_text (BM25) and its
embedding (k-NN) together, and checks that it comes back as the top hit.
Latency is the server-side `took` (ms); the median of --runs runs after one
warm-up must be below --max-ms.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from . import settings


def hybrid_query(text, vector, k=10):
    return {
        "size": k,
        "_source": ["adgroup_id", "ad_text", "cate_id", "brand", "price_tier"],
        "query": {"bool": {"should": [
            {"match": {"ad_text": {"query": text}}},
            {"knn": {"embedding": {"vector": [float(x) for x in vector], "k": k}}},
        ]}},
    }


def run(client, index, probe, runs=5, max_ms=20.0):
    count = client.count(index=index)["count"]
    body = hybrid_query(probe.ad_text, probe.embedding)
    client.search(index=index, body=body)               # warm-up
    tooks, res = [], None
    for _ in range(runs):
        res = client.search(index=index, body=body)
        tooks.append(res["took"])
    hits = res["hits"]["hits"]
    top = hits[0]["_source"]["adgroup_id"] if hits else None
    med = statistics.median(tooks)
    checks = {
        "_count > 0": count > 0,
        "hybrid query returns hits": bool(hits),
        "probe ad is top hit": top == str(probe.adgroup_id),
        f"median took < {max_ms} ms": med < max_ms,
    }
    return {"index": index, "_count": count, "probe_adgroup_id": str(probe.adgroup_id),
            "probe_text": probe.ad_text, "top_hit": top,
            "top_score": hits[0]["_score"] if hits else None,
            "took_ms_runs": tooks, "took_ms_median": med, "checks": checks}


def probe_from_index(client, index, seed=42):
    """Pick the probe ad from the index itself (no local data files needed, e.g. on a laptop
    that only has the app): one random ad seen in training, with its stored text and vector."""
    body = {"size": 1, "_source": ["adgroup_id", "ad_text", "embedding"],
            "query": {"function_score": {"query": {"term": {"in_train": True}},
                                         "random_score": {"seed": seed, "field": "_seq_no"}}}}
    src = client.search(index=index, body=body)["hits"]["hits"][0]["_source"]
    return SimpleNamespace(adgroup_id=src["adgroup_id"], ad_text=src["ad_text"], embedding=src["embedding"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ads", default="data/day11/ads.parquet")
    ap.add_argument("--index", default=settings.opensearch_index())
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--max-ms", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    client = settings.opensearch_client()
    if Path(a.ads).exists():
        ads = pd.read_parquet(a.ads)
        probe = ads[ads.in_train].sample(1, random_state=a.seed).iloc[0]
    else:                                   # laptop without data/: probe ad comes from the index
        print(f"({a.ads} not found: taking the probe ad from the index itself)")
        probe = probe_from_index(client, a.index, a.seed)
    out = run(client, a.index, probe, a.runs, a.max_ms)
    print(json.dumps(out, indent=2, default=str))
    for name, ok in out["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(out["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
