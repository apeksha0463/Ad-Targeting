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
    return {"size": k, "_source": False, "query": q}


def knn_query(vector, k, filters=None):
    knn = {"vector": [float(x) for x in vector], "k": k}
    if filters:
        knn["filter"] = {"bool": {"filter": filters}}
    return {"size": k, "_source": False, "query": {"knn": {"embedding": knn}}}


def ids(resp):
    return [h["_id"] for h in resp["hits"]["hits"]]


KNN_WEIGHT = 0.5   # tuned on validation: 0.5 beat 1.0 and 0.25 for Recall@100


def rrf_fuse(ranked_lists, k=10, rrf_k=RRF_K, weights=None):
    """(Weighted) RRF: score(d) = sum_L w_L / (rrf_k + rank_L(d)). Returns
    [(id, score, {list_no: rank})] best first. weights default to 1 per list."""
    weights = weights or [1.0] * len(ranked_lists)
    score, ranks = {}, {}
    for li, lst in enumerate(ranked_lists):
        for r, d in enumerate(lst, start=1):
            score[d] = score.get(d, 0.0) + weights[li] / (rrf_k + r)
            ranks.setdefault(d, {})[li] = r
    order = sorted(score, key=lambda d: (-score[d], d))
    return [(d, score[d], ranks[d]) for d in order[:k]]


def search(client, index, text, vector, k=10, depth=None, filters=None, timeout_s=None,
           knn_weight=KNN_WEIGHT):
    """BM25 and k-NN in ONE msearch request (run in parallel inside OpenSearch), fused by RRF.

    Returns {'bm25': [...], 'knn': [...], 'rrf': [...], 'took_ms': int (slowest of the two)}.
    timeout_s: optional hard client timeout (Day 10: cap retrieval calls, degrade on timeout).
    """
    depth = depth or max(k, 50)
    bodies = []
    if text:
        bodies.append(("bm25", bm25_query(text, depth, filters)))
    if vector is not None:
        bodies.append(("knn", knn_query(vector, depth, filters)))
    out = {"bm25": [], "knn": [], "rrf": [], "fused": [], "took_ms": 0}
    if not bodies:
        return out
    payload = []
    for _, body in bodies:
        payload += [{"index": index}, body]
    kw = {"request_timeout": timeout_s} if timeout_s else {}
    resp = client.msearch(body=payload, **kw)["responses"]
    lists, weights = [], []
    for (name, _), r in zip(bodies, resp):
        if "error" in r:
            continue
        got = ids(r)
        out[name] = got[:k]
        lists.append(got)
        weights.append(knn_weight if name == "knn" else 1.0)
        out["took_ms"] = max(out["took_ms"], r.get("took", 0))
    out["fused"] = rrf_fuse(lists, k, weights=weights)
    out["rrf"] = [d for d, _, _ in out["fused"]]
    return out
