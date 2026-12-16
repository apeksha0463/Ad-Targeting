"""Candidate generation and recall evaluation (BM25 vs vector vs RRF).

    python -m retrieval.candidates                 # data/day11: index = train ads, queries = test users
    python -m retrieval.candidates --ui-subset     # small real demo on ui_data (150 test users)

For each test user with at least one click on an indexed ad:
  * text query   = the user's most frequent history categories and brands,
                   written the way ad_text is ("category 6261 ... brand 42")
  * vector query = history-weighted mean of the per-category mean ad embeddings
Recall@K = share of the user's clicked (indexed) test ads found in the top K.
Both queries use only the user's history, never the test impressions.

Writes reports/candidate_recall.json and reports/candidate_recall.md.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import hybrid, ingest_opensearch, settings

KS = (10, 50, 100)


def user_query(cate_his, brand_his, n_cate=10, n_brand=5):   # 10 + 5 tuned on validation
    cc = Counter(int(c) for c in cate_his if c)
    bc = Counter(int(b) for b in brand_his if b)
    parts = [f"category {c}" for c, _ in cc.most_common(n_cate)]
    parts += [f"brand {b}" for b, _ in bc.most_common(n_brand)]
    return " ".join(parts), cc


def category_vectors(ads):
    emb = np.vstack(ads.embedding.to_numpy())
    df = pd.DataFrame(emb).assign(cate_id=ads.cate_id.to_numpy())
    return {int(c): g.drop(columns="cate_id").mean().to_numpy() for c, g in df.groupby("cate_id")}


def user_vector(cate_counts, cvec):
    vs = [(cvec[c], n) for c, n in cate_counts.items() if c in cvec]
    if not vs:
        return None
    v = sum(vec * n for vec, n in vs) / sum(n for _, n in vs)
    nrm = np.linalg.norm(v)
    return v / nrm if nrm else None


def history_vectors(train, ads, users, last_n=50, click_weight=3.0):
    """User vector from the user's OWN training ads (last 50, clicks weighted 3x).
    4x better Recall@100 than the category-average vector on validation."""
    emb = dict(zip(ads.adgroup_id, ads.embedding))
    tr = train[train.userid.isin(set(users))].sort_values("event_idx")
    out = {}
    for u, g in tr.groupby("userid"):
        g = g.tail(last_n)
        w = np.where(g.clk.to_numpy() == 1, click_weight, 1.0)
        v = np.average(np.vstack([emb[a] for a in g.adgroup_id]), axis=0, weights=w)
        n = np.linalg.norm(v)
        if n:
            out[u] = v / n
    return out


def evaluate(client, index, ads, test, ks=KS, max_users=None, seed=42):
    indexed = set(ads.adgroup_id.astype(str))
    clicks = test[test.clk == 1].assign(aid=lambda d: d.adgroup_id.astype(str))
    clicks = clicks[clicks.aid.isin(indexed)]
    users = clicks.userid.drop_duplicates()
    if max_users and len(users) > max_users:
        users = users.sample(max_users, random_state=seed)
    last = test.sort_values("row_id").drop_duplicates("userid", keep="last").set_index("userid")
    cvec = category_vectors(ads)
    kmax = max(ks)
    hits = {m: {k: [] for k in ks} for m in ("bm25", "knn", "rrf")}
    tooks = []
    for u in users:
        text, cc = user_query(last.at[u, "cate_his"], last.at[u, "brand_his"])
        vec = user_vector(cc, cvec)
        res = hybrid.search(client, index, text or None, vec, k=kmax, depth=kmax)
        tooks.append(res["took_ms"])
        truth = set(clicks.loc[clicks.userid == u, "aid"])
        for m in hits:
            for k in ks:
                hits[m][k].append(len(truth & set(res[m][:k])) / len(truth))
    out = {"index": index, "users_evaluated": int(len(users)), "indexed_ads": len(indexed),
           "median_took_ms_bm25_plus_knn": float(np.median(tooks)) if tooks else None,
           "recall": {m: {f"@{k}": round(float(np.mean(v)), 4) if v else None
                          for k, v in d.items()} for m, d in hits.items()}}
    return out


def ui_subset_frames(data_dir="ui_data", seed=42):
    """Real demo: catalog = every ad in ui_data with a 64-d embedding (fitted on
    ads seen in train), queries = the 150 test users."""
    from data_pipeline import fusion

    d = Path(data_dir)
    test = pd.read_parquet(d / "ui_test_subset.parquet")
    exp = pd.read_parquet(d / "ad_exposure.parquet")
    ads = test.drop_duplicates("adgroup_id")[fusion.AD_COLS].merge(exp, on="adgroup_id", how="left")
    ads["in_train"] = ads.train_impressions.notna()
    ads[["train_impressions", "train_clicks"]] = ads[["train_impressions", "train_clicks"]].fillna(0).astype("int64")
    ads["price_tier"] = [fusion.TIERS[t] for t in np.digitize(ads.price, [0.25, 0.5, 0.75])]
    ads, _ = fusion.add_embeddings(ads, seed=seed)
    return ads, test


def write(res, out_dir="reports"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidate_recall.json").write_text(json.dumps(res, indent=2))
    ks = list(next(iter(res["recall"].values())))
    lines = ["# Candidate recall: BM25 vs vector vs RRF", "",
             f"Index `{res['index']}`, {res['indexed_ads']:,} ads; {res['users_evaluated']} test users "
             f"with a click on an indexed ad. Source: {res.get('source', '')}. "
             "Generated by `python -m retrieval.candidates`.", "",
             "| retriever | " + " | ".join(f"Recall{k}" for k in ks) + " |",
             "|---|" + "---|" * len(ks)]
    for m, r in res["recall"].items():
        lines.append(f"| {m} | " + " | ".join(f"{r[k]:.3f}" for k in ks) + " |")
    lines.append("| random (expected) | " + " | ".join(
        f"{min(1.0, int(k[1:]) / res['indexed_ads']):.3f}" for k in ks) + " |")
    lines += ["", f"Median latency for one BM25 + one k-NN query: {res['median_took_ms_bm25_plus_knn']} ms.", ""]
    (out / "candidate_recall.md").write_text("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/day11")
    ap.add_argument("--ui-subset", action="store_true", help="real demo on ui_data instead")
    ap.add_argument("--index", default=None)
    ap.add_argument("--max-users", type=int, default=2000)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)

    client = settings.opensearch_client()
    if a.ui_subset:
        index = a.index or settings.opensearch_index() + "_ui"
        ads, test = ui_subset_frames()
        ingest_opensearch.create_index(client, index, recreate=True)
        ingest_opensearch.ingest(client, ads, index)
        source = "ui_data (150 real test users, all their candidate ads indexed)"
    else:
        index = a.index or settings.opensearch_index()
        d = Path(a.data_dir)
        ads = pd.read_parquet(d / "ads.parquet")
        ads = ads[ads.in_train]                 # what ingest_opensearch indexes by default
        test = pd.read_parquet(d / "test.parquet")
        source = f"{a.data_dir} (train ads indexed, test users queried)"
    t0 = time.time()
    res = evaluate(client, index, ads, test, max_users=a.max_users)
    res.update(source=source, seconds=round(time.time() - t0, 1))
    write(res, a.out)
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
