"""Graph candidate generation on Neptune with Gremlin (adapted from the Day 8 lab).

    python -m retrieval.graph_recs --user 12345 [--min-clicks 0] [--fanout 25]

Three traversals over the train-only graph built by retrieval/neptune_export.py.
An edge user -impressed-> ad counts as positive when clicks >= min_clicks
(0 = any impression, "lookalike" targeting; 1 = clicked).

  2-hop peers      user -> ad <- peer                    (lookalike users)
  3-hop CF         user -> ad <- peer -> new ad          (collaborative candidates,
                   with a per-ad fan-out cap via local(...limit(fanout)) so
                   very popular "hub" ads do not explode the traversal)
  KG cold start    user -> ad -> category <- cold ad     (is_cold_start = true:
                   ads with no impressions yet, reached through metadata)

Each function returns a DataFrame and the Gremlin text it ran, so the same
query can be pasted into a Neptune Workbench %%gremlin cell.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import settings


def _q(user_vid, body):
    return f"g.V('{user_vid}').as('u')\n" + body


def two_hop_peers(g, user_vid, min_clicks=0, top_k=10):
    from gremlin_python.process.traversal import Column, Order, P, Scope, T

    t0 = time.perf_counter()
    if not g.V(user_vid).hasNext():
        return pd.DataFrame(), "", 0.0
    res = (g.V(user_vid).as_("u")
           .outE("impressed").has("clicks", P.gte(min_clicks)).inV()
           .inE("impressed").has("clicks", P.gte(min_clicks)).outV()
           .where(P.neq("u"))
           .groupCount().by(T.id)
           .order(Scope.local).by(Column.values, Order.desc)
           .limit(Scope.local, top_k)).next()
    rows = [{"rank": i + 1, "peer": p, "shared_ads": int(n)}
            for i, (p, n) in enumerate(sorted(res.items(), key=lambda x: -x[1]))]
    text = _q(user_vid, f"""  .outE('impressed').has('clicks', gte({min_clicks})).inV()
  .inE('impressed').has('clicks', gte({min_clicks})).outV()
  .where(neq('u'))
  .groupCount().by(id)
  .order(local).by(values, desc)
  .limit(local, {top_k})""")
    return pd.DataFrame(rows), text, round((time.perf_counter() - t0) * 1000, 1)


def three_hop_cf(g, user_vid, min_clicks=0, fanout=25, top_k=10):
    from gremlin_python.process.graph_traversal import __
    from gremlin_python.process.traversal import Column, Order, P, Scope, T

    t0 = time.perf_counter()
    if not g.V(user_vid).hasNext():
        return pd.DataFrame(), "", 0.0
    hop2 = __.inE("impressed").has("clicks", P.gte(min_clicks))
    if fanout:
        hop2 = hop2.limit(fanout)
    res = (g.V(user_vid).as_("u")
           .out("impressed").aggregate("seen")
           .V(user_vid).outE("impressed").has("clicks", P.gte(min_clicks)).inV()
           .local(hop2).outV()
           .where(P.neq("u"))
           .outE("impressed").has("clicks", P.gte(min_clicks)).inV()
           .where(P.without("seen"))
           .groupCount().by(T.id)
           .order(Scope.local).by(Column.values, Order.desc)
           .limit(Scope.local, top_k)).next()
    rows = [{"rank": i + 1, "adgroup_id": int(str(a).split(":")[1]), "paths": int(n)}
            for i, (a, n) in enumerate(sorted(res.items(), key=lambda x: -x[1]))]
    cap = f".limit({fanout})" if fanout else ""
    text = _q(user_vid, f"""  .out('impressed').aggregate('seen')
  .V('{user_vid}').outE('impressed').has('clicks', gte({min_clicks})).inV()
  .local(__.inE('impressed').has('clicks', gte({min_clicks})){cap}).outV()
  .where(neq('u'))
  .outE('impressed').has('clicks', gte({min_clicks})).inV()
  .where(without('seen'))
  .groupCount().by(id)
  .order(local).by(values, desc)
  .limit(local, {top_k})""")
    return pd.DataFrame(rows), text, round((time.perf_counter() - t0) * 1000, 1)


def kg_cold_start(g, user_vid, min_clicks=0, top_k=10):
    """Cold-start ads in categories the user engaged with, with one path each."""
    from gremlin_python.process.graph_traversal import __
    from gremlin_python.process.traversal import Column, Order, P, Scope, T

    t0 = time.perf_counter()
    if not g.V(user_vid).hasNext():
        return pd.DataFrame(), "", 0.0
    res = (g.V(user_vid).as_("u")
           .out("impressed").aggregate("seen")
           .V(user_vid).outE("impressed").has("clicks", P.gte(min_clicks)).inV()
           .out("in_category").in_("in_category")
           .where(P.without("seen"))
           .has("is_cold_start", True)
           .groupCount().by(T.id)
           .order(Scope.local).by(Column.values, Order.desc)
           .limit(Scope.local, top_k)).next()
    rows = []
    for i, (a, n) in enumerate(sorted(res.items(), key=lambda x: -x[1])):
        p = (g.V(user_vid).outE("impressed").has("clicks", P.gte(min_clicks)).inV()
             .out("in_category").in_("in_category").hasId(a)
             .path().by(T.id).limit(1).toList())
        rows.append({"rank": i + 1, "adgroup_id": int(str(a).split(":")[1]),
                     "category_paths": int(n),
                     "path": " -> ".join(str(x) for x in p[0].objects) if p else ""})
    text = _q(user_vid, f"""  .out('impressed').aggregate('seen')
  .V('{user_vid}').outE('impressed').has('clicks', gte({min_clicks})).inV()
  .out('in_category').in('in_category')
  .where(without('seen'))
  .has('is_cold_start', true)
  .path().by(id).limit({top_k})""")
    return pd.DataFrame(rows), text, round((time.perf_counter() - t0) * 1000, 1)


def recommend(g, userid, min_clicks=0, fanout=25, top_k=10):
    """All three traversals for one user id (int or 'user:<id>')."""
    u = userid if str(userid).startswith("user:") else f"user:{int(userid)}"
    out = {}
    for name, fn, kw in (("peers", two_hop_peers, {}),
                         ("cf", three_hop_cf, {"fanout": fanout}),
                         ("cold", kg_cold_start, {})):
        df, text, ms = fn(g, u, min_clicks=min_clicks, top_k=top_k, **kw)
        out[name] = {"rows": df, "gremlin": text, "ms": ms}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--min-clicks", type=int, default=0)
    ap.add_argument("--fanout", type=int, default=25)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args(argv)
    g, conn = settings.gremlin_traversal()
    try:
        res = recommend(g, a.user, a.min_clicks, a.fanout, a.k)
    finally:
        conn.close()
    for name, r in res.items():
        print(f"\n=== {name} ({r['ms']} ms)\n{r['gremlin']}")
        print(r["rows"].to_string(index=False) if len(r["rows"]) else "(no results)")
    return {k: {"rows": v["rows"].to_dict("records"), "ms": v["ms"]} for k, v in res.items()}


if __name__ == "__main__":
    print(json.dumps({"ok": bool(main())}))
