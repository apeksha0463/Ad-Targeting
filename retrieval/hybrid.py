"""Hybrid BM25 + vector retrieval fused with Reciprocal Rank Fusion (RRF).

    rrf(d) = sum over result lists L of 1 / (RRF_K + rank_L(d))     RRF_K = 60

Fusion is done client-side, so it works on every OpenSearch version (server-side
RRF needs 2.19+ and a search pipeline). Each list is fetched with its own query,
and the fused order is returned with the per-list ranks for inspection.
"""
from __future__ import annotations

RRF_K = 60


def bm25_query(text, k, filters=None):
    q = {"match": {"ad_text": {"query": text}}}
    if filters:
        q = {"bool": {"must": q, "filter": filters}}
    return {"size": k, "_source": ["adgroup_id"], "query": q}


def knn_query(vector, k, filters=None):
    knn = {"vector": [float(x) for x in vector], "k": k}
    if filters:
        knn["filter"] = {"bool": {"filter": filters}}
    return {"size": k, "_source": ["adgroup_id"], "query": {"knn": {"embedding": knn}}}


def ids(resp):
    return [h["_id"] for h in resp["hits"]["hits"]]


def rrf_fuse(ranked_lists, k=10, rrf_k=RRF_K):
    """Fuse ranked id lists. Returns [(id, score, {list_no: rank})] best first."""
    score, ranks = {}, {}
    for li, lst in enumerate(ranked_lists):
        for r, d in enumerate(lst, start=1):
            score[d] = score.get(d, 0.0) + 1.0 / (rrf_k + r)
            ranks.setdefault(d, {})[li] = r
    order = sorted(score, key=lambda d: (-score[d], d))
    return [(d, score[d], ranks[d]) for d in order[:k]]


def search(client, index, text, vector, k=10, depth=None, filters=None):
    """Return {'bm25': [...], 'knn': [...], 'rrf': [...], 'took_ms': int}."""
    depth = depth or max(k, 50)
    r1 = client.search(index=index, body=bm25_query(text, depth, filters)) if text else None
    r2 = client.search(index=index, body=knn_query(vector, depth, filters)) if vector is not None else None
    lists = [ids(r) for r in (r1, r2) if r is not None]
    return {
        "bm25": ids(r1)[:k] if r1 else [],
        "knn": ids(r2)[:k] if r2 else [],
        "rrf": [d for d, _, _ in rrf_fuse(lists, k)],
        "took_ms": sum(r["took"] for r in (r1, r2) if r is not None),
    }
