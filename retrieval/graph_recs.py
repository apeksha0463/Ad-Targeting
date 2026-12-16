"""Graph candidate generation on Neptune with Gremlin (adapted from the Day 8 lab).

    python -m retrieval.graph_recs --user 12345 [--min-clicks 0] [--fanout 15]

Three traversals over the train-only graph built by retrieval/neptune_export.py.
An edge user -impressed-> ad counts as positive when clicks >= min_clicks
(0 = any impression, "lookalike" targeting; 1 = clicked).

  2-hop peers      user -> ad <- peer                    (lookalike users)
  3-hop CF         user -> ad <- peer -> new ad          (collaborative candidates,
                   with a per-ad fan-out cap via local(...limit(fanout)) so
                   very popular "hub" ads do not explode the traversal)
  KG cold start    user -> ad -> category <-new_in_category- cold ad
                   (ads with no impressions yet, reached through metadata; the separate
                   edge label avoids scanning every ad of a hub category)

Each function returns a DataFrame and the Gremlin text it ran, so the same
query can be pasted into a Neptune Workbench %%gremlin cell.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import settings
from .neptune_export import parse_vid, vid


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


USER_ADS_CAP = 30        # start walks from at most the user's 30 most-clicked ads
TOP_CATEGORIES = 10      # cold-start: the user's 10 most frequent categories
PER_CATEGORY = 5         # ... and at most 5 new ads from each


def three_hop_cf(g, user_vid, min_clicks=0, fanout=15, top_k=10, user_cap=USER_ADS_CAP):
    """user -> ad <- peer -> new ad. Both ends are capped: the user's own ads (user_cap, most
    clicked first) and peers per ad (fanout), so heavy users and hub ads stay fast (Day 12)."""
    from gremlin_python.process.graph_traversal import __
    from gremlin_python.process.traversal import Column, Order, P, Scope, T

    t0 = time.perf_counter()
    if not g.V(user_vid).hasNext():
        return pd.DataFrame(), "", 0.0
    hop2 = __.inE("impressed").has("clicks", P.gte(min_clicks))
    if fanout:
        hop2 = hop2.limit(fanout)
    res = (g.V(user_vid).as_("u")
           .sideEffect(__.out("impressed").aggregate("seen"))
           .outE("impressed").has("clicks", P.gte(min_clicks))
           .order().by("clicks", Order.desc).limit(user_cap).inV()
           .local(hop2).outV()
           .where(P.neq("u"))
           .local(__.outE("impressed").has("clicks", P.gte(min_clicks)).limit(fanout or 10**6)).inV()
           .where(P.without("seen"))
           .groupCount().by(T.id)
           .order(Scope.local).by(Column.values, Order.desc)
           .limit(Scope.local, top_k)).next()
    rows = [{"rank": i + 1, "adgroup_id": parse_vid(a)[1], "paths": int(n)}
            for i, (a, n) in enumerate(sorted(res.items(), key=lambda x: -x[1]))]
    cap = f".limit({fanout})" if fanout else ""
    text = _q(user_vid, f"""  .sideEffect(__.out('impressed').aggregate('seen'))
  .outE('impressed').has('clicks', gte({min_clicks}))
  .order().by('clicks', desc).limit({user_cap}).inV()
  .local(__.inE('impressed').has('clicks', gte({min_clicks})){cap}).outV()
  .where(neq('u'))
  .local(__.outE('impressed').has('clicks', gte({min_clicks})){cap}).inV()
  .where(without('seen'))
  .groupCount().by(id)
  .order(local).by(values, desc)
  .limit(local, {top_k})""")
    return pd.DataFrame(rows), text, round((time.perf_counter() - t0) * 1000, 1)


def kg_cold_start(g, user_vid, min_clicks=0, top_k=10, with_paths=True,
                  top_categories=TOP_CATEGORIES, per_category=PER_CATEGORY):
    """Cold-start ads (no impressions yet) in the user's most frequent categories.

    Step 1: the user's top categories, weighted by how many of their ads fall in each.
    Step 2: at most `per_category` new ads per category via the new_in_category label
            (local limit = supernode cap). Score = the category's weight.
    """
    from gremlin_python.process.graph_traversal import __
    from gremlin_python.process.traversal import Column, Order, P, Scope, T

    t0 = time.perf_counter()
    if not g.V(user_vid).hasNext():
        return pd.DataFrame(), "", 0.0
    cats = (g.V(user_vid).outE("impressed").has("clicks", P.gte(min_clicks)).inV()
            .out("in_category").groupCount().by(T.id)
            .order(Scope.local).by(Column.values, Order.desc)
            .limit(Scope.local, top_categories)).next()
    rows, seen = [], set()
    for cat, weight in sorted(cats.items(), key=lambda x: -x[1]):
        new_ads = g.V(cat).local(__.in_("new_in_category").limit(per_category)).id_().toList()
        for a in new_ads:
            if a in seen:
                continue
            seen.add(a)
            path = ""
            if with_paths:
                p = (g.V(user_vid).outE("impressed").inV().where(__.out("in_category").hasId(cat))
                     .limit(1).path().by(T.id).toList())
                path = " -> ".join([*(str(x) for x in p[0].objects), str(cat), str(a)]) if p else ""
            rows.append({"adgroup_id": parse_vid(a)[1], "category_paths": int(weight), "path": path})
            if len(rows) >= top_k:
                break
        if len(rows) >= top_k:
            break
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    text = _q(user_vid, f"""  .outE('impressed').has('clicks', gte({min_clicks})).inV()
  .out('in_category').groupCount().by(id)
  .order(local).by(values, desc).limit(local, {top_categories})
// then for each top category c:
g.V(c).local(__.in('new_in_category').limit({per_category}))""")
    df = pd.DataFrame(rows, columns=["rank", "adgroup_id", "category_paths", "path"])
    return df, text, round((time.perf_counter() - t0) * 1000, 1)


def recommend(g, userid, min_clicks=0, fanout=15, top_k=10):
    """All three traversals for one user id (int or 'user:<id>')."""
    u = str(userid) if "_U_" in str(userid) else vid("user", userid)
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
    ap.add_argument("--fanout", type=int, default=15)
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
