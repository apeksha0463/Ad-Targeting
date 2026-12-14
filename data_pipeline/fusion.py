"""Multi-modal fusion: tabular profile + behaviour history + ad text + ad vector.

Four views of every impression are joined into one row and one ad catalog:

1. tabular   user profile columns and ad metadata (ids, price tier)
2. sequence  parsed btag/cate/brand histories and the affinity features
3. text      the template ``ad_text`` sentence (BM25 field for retrieval)
4. vector    a dense ``embedding`` per ad: TF-IDF(ad_text) + one-hot(cate,
             brand, price tier), reduced with TruncatedSVD and L2-normalised

Everything that is *fitted* (price edges, TF-IDF vocabulary, SVD) is fitted on
the train split only, so val/test never influence the features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .features import TIERS

AD_COLS = ["adgroup_id", "cate_id", "campaign_id", "customer", "brand", "price", "ad_text"]
USER_COLS = ["userid", "cms_segid", "cms_group_id", "final_gender_code", "age_level",
             "pvalue_level", "shopping_level", "occupation", "new_user_class_level"]
EMBED_DIM = 64


def build_ad_catalog(train, others, edges):
    """One row per ad seen in any split; ``in_train`` marks the warm catalog.

    Exposure counts come from train only. Cold ads keep their metadata (it is
    not label data) but get train_impressions = 0.
    """
    frames = [train.assign(_src=0)] + [o.assign(_src=1) for o in others]
    allrows = pd.concat([f[AD_COLS + ["_src"]] for f in frames], ignore_index=True)
    # metadata from the earliest split the ad appears in
    ads = (allrows.sort_values("_src", kind="stable")
           .drop_duplicates("adgroup_id").drop(columns="_src").reset_index(drop=True))
    exp = train.groupby("adgroup_id").clk.agg(train_impressions="size", train_clicks="sum")
    ads = ads.merge(exp, on="adgroup_id", how="left")
    ads["in_train"] = ads.train_impressions.notna()
    ads[["train_impressions", "train_clicks"]] = (
        ads[["train_impressions", "train_clicks"]].fillna(0).astype("int64"))
    ads["price_tier"] = [TIERS[t] for t in
                         np.searchsorted(edges, ads.price.to_numpy(), side="right")]
    return ads


def build_user_table(train):
    """One row per user seen in train (latest profile by event_idx)."""
    return (train.sort_values("event_idx").drop_duplicates("userid", keep="last")[USER_COLS]
            .reset_index(drop=True))


def _onehot(values, vocab):
    rows, cols = [], []
    for r, v in enumerate(values):
        j = vocab.get(v)
        if j is not None:
            rows.append(r)
            cols.append(j)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(values), len(vocab)))


def add_embeddings(ads, dim=EMBED_DIM, seed=42):
    """Add a dense L2-normalised ``embedding`` column. Fitted on in_train ads only."""
    warm = ads[ads.in_train]
    tfidf = TfidfVectorizer(token_pattern=r"[A-Za-z]+-?[A-Za-z]*|\d+", min_df=1)
    tfidf.fit(warm.ad_text)
    vocabs = {c: {v: i for i, v in enumerate(sorted(warm[c].unique()))}
              for c in ("cate_id", "brand", "price_tier")}
    vocabs["brand"].pop(0, None)                     # brand 0 = unknown, no signal
    vocabs["brand"] = {v: i for i, v in enumerate(vocabs["brand"])}

    def featurize(df):
        return sp.hstack([tfidf.transform(df.ad_text),
                          _onehot(df.cate_id.tolist(), vocabs["cate_id"]),
                          0.5 * _onehot(df.brand.tolist(), vocabs["brand"]),
                          0.25 * _onehot(df.price_tier.tolist(), vocabs["price_tier"])]).tocsr()

    Xw = featurize(warm)
    k = max(1, min(dim, Xw.shape[1] - 1, Xw.shape[0] - 1))
    svd = TruncatedSVD(n_components=k, random_state=seed).fit(Xw)
    Z = normalize(svd.transform(featurize(ads))).astype(np.float32)
    if k < dim:                                      # tiny datasets: pad to fixed dim
        Z = np.hstack([Z, np.zeros((len(ads), dim - k), np.float32)])
    ads = ads.copy()
    ads["embedding"] = list(Z)
    return ads, {"embed_dim": dim, "svd_components": int(k),
                 "svd_explained_variance": round(float(svd.explained_variance_ratio_.sum()), 4)}


def join_coverage(df, users, ads):
    """Percent of rows in df that each join/modality covers."""
    n = max(len(df), 1)
    warm_ads = set(ads.loc[ads.in_train, "adgroup_id"])
    emb_ads = set(ads.loc[ads.embedding.notna(), "adgroup_id"]) if "embedding" in ads else set()

    def pct(mask):
        return round(100.0 * float(np.sum(mask)) / n, 2)

    return {
        "user_profile_in_train_pct": pct(df.userid.isin(set(users.userid))),
        "ad_in_train_catalog_pct": pct(df.adgroup_id.isin(warm_ads)),
        "ad_embedding_pct": pct(df.adgroup_id.isin(emb_ads)),
        "ad_text_pct": pct(df.ad_text.notna() & (df.ad_text.str.len() > 0)),
        "history_nonempty_pct": pct(df.hist_len > 0),
        "brand_known_pct": pct(df.brand != 0),
        "pvalue_known_pct": pct(df.pvalue_level != 0),
        "city_level_known_pct": pct(df.new_user_class_level != 0),
    }
