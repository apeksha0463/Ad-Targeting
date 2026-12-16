"""Live OpenSearch + Neptune calls used by the Streamlit app.

Everything here fails soft: if a service is not configured or not reachable,
`status()` says why and the app shows that instead of crashing.
"""
from __future__ import annotations

import socket
from urllib.parse import urlparse

import numpy as np

from . import candidates, hybrid, settings


def _tcp_ok(host, port, timeout=3.0):
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def opensearch_status(index=None):
    index = index or settings.opensearch_index()
    out = {"service": "OpenSearch", "mode": settings.opensearch_mode(), "index": index, "ok": False}
    try:
        client = settings.opensearch_client(timeout=5)
        info = client.info()
        out["version"] = info.get("version", {}).get("number")
        if not client.indices.exists(index=index):
            out["detail"] = (f"connected, but index '{index}' does not exist yet: run "
                             "python -m retrieval.ingest_opensearch --recreate "
                             "(or python -m retrieval.candidates --ui-subset for team1_ads_ui)")
            return out
        out.update(ok=True, docs=client.count(index=index)["count"], detail="connected")
    except RuntimeError as e:            # placeholders not filled in
        out["detail"] = str(e)
    except ImportError:
        out["detail"] = "opensearch-py is not installed (pip install opensearch-py)"
    except Exception as e:  # noqa: BLE001 - shown to the user
        out["detail"] = f"not reachable: {type(e).__name__}"
    return out


def neptune_status():
    out = {"service": "Neptune", "mode": settings.neptune_mode(), "ok": False}
    try:
        url = urlparse(settings.neptune_http_url())
        out["endpoint"] = settings.neptune_ws_url()
        if not _tcp_ok(url.hostname, url.port or 8182):
            out["detail"] = ("not reachable (Neptune only answers inside its VPC: run the app on "
                             "EC2 / Workbench in that VPC)" if out["mode"] == "aws" else
                             "not reachable: start it with docker compose up -d")
            return out
        g, conn = settings.gremlin_traversal()
        try:
            out["vertices"] = g.V().count().next()
            out["cold_ads"] = g.V().has("ad", "is_cold_start", True).count().next()
        finally:
            conn.close()
        out.update(ok=True, detail="connected")
    except RuntimeError as e:
        out["detail"] = str(e)
    except ImportError:
        out["detail"] = "gremlinpython is not installed (pip install gremlinpython)"
    except Exception as e:  # noqa: BLE001
        out["detail"] = f"error: {type(e).__name__}"
    return out


def _texts(client, index, ids):
    if not ids:
        return {}
    r = client.mget(index=index, body={"ids": ids}, _source=["ad_text", "in_train"])
    return {d["_id"]: d["_source"] for d in r["docs"] if d.get("found")}


def user_vector_from_index(client, index, cate_counts, per_cate=50):
    """History-weighted mean of the embeddings of indexed ads in the user's categories."""
    top = [c for c, _ in cate_counts.most_common(5)]
    if not top:
        return None
    r = client.search(index=index, body={
        "size": per_cate * len(top), "_source": ["cate_id", "embedding"],
        "query": {"terms": {"cate_id": [str(c) for c in top]}}})
    vecs, w = [], []
    for h in r["hits"]["hits"]:
        vecs.append(h["_source"]["embedding"])
        w.append(cate_counts.get(int(h["_source"]["cate_id"]), 0))
    if not vecs or not sum(w):
        return None
    v = np.average(np.asarray(vecs, float), axis=0, weights=w)
    n = np.linalg.norm(v)
    return v / n if n else None


def user_candidates(cate_his, brand_his, index=None, k=10):
    """BM25, k-NN and RRF candidate lists for one user's history."""
    index = index or settings.opensearch_index()
    client = settings.opensearch_client(timeout=10)
    text, cc = candidates.user_query(cate_his, brand_his)
    vec = user_vector_from_index(client, index, cc)
    res = hybrid.search(client, index, text or None, vec, k=k)
    docs = _texts(client, index, sorted({d for m in ("bm25", "knn", "rrf") for d in res[m]}))
    lists = {m: [{"rank": i + 1, "adgroup_id": d, **docs.get(d, {})} for i, d in enumerate(res[m])]
             for m in ("bm25", "knn", "rrf")}
    return {"query_text": text, "took_ms": res["took_ms"], "has_vector": vec is not None, **lists}


def text_search(query, index=None, k=10):
    index = index or settings.opensearch_index()
    client = settings.opensearch_client(timeout=10)
    r = client.search(index=index, body={"size": k, "_source": ["ad_text", "in_train"],
                                         "query": {"match": {"ad_text": {"query": query}}}})
    return {"took_ms": r["took"], "total": r["hits"]["total"]["value"],
            "hits": [{"rank": i + 1, "adgroup_id": h["_id"], "bm25_score": round(h["_score"], 3),
                      **h["_source"]} for i, h in enumerate(r["hits"]["hits"])]}


def graph_candidates(userid, k=10, min_clicks=0, fanout=25):
    from . import graph_recs

    g, conn = settings.gremlin_traversal()
    try:
        return graph_recs.recommend(g, userid, min_clicks=min_clicks, fanout=fanout, top_k=k)
    finally:
        conn.close()
