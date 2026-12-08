"""Sequence parsing, fused engagement score and synthesized ad text."""
import numpy as np
import pandas as pd

from . import config

SEQ_COLS = ["btag_his", "cate_his", "brand_his"]


def parse_sequence(value):
    """'4576^6734' -> [4576, 6734]; missing -> []."""
    if not isinstance(value, str):
        return [] if pd.isna(value) else [int(value)]
    return [int(float(x)) for x in value.split("^") if x]


def parse_histories(df):
    df = df.copy()
    for col in SEQ_COLS:
        df[col] = [parse_sequence(v)[-config.MAX_SEQ_LEN:] for v in df[col]]
    lengths = [{len(a), len(b), len(c)} for a, b, c in zip(*(df[c] for c in SEQ_COLS))]
    bad = sum(len(s) > 1 for s in lengths)
    if bad:
        print(f"warning: {bad} rows have history columns of unequal length")
    df["hist_len"] = [len(x) for x in df["cate_his"]]
    return df


def _affinity(btags, history, target):
    """Share of behavior weight in the history that matches the target (0..1)."""
    if target == 0:                     # 0 = unknown/rare id, never a match
        return 0.0
    weights = [config.BTAG_WEIGHTS.get(b, 0.0) for b in btags]
    total = sum(weights)
    if not total:
        return 0.0
    return sum(w for w, h in zip(weights, history) if h == target) / total


def add_engagement_score(df):
    """Training TARGET only. It contains clk, so never use it as a model input.
    cate_affinity and brand_affinity are history-only and safe as inputs."""
    df["cate_affinity"] = [_affinity(b, h, t) for b, h, t in
                           zip(df.btag_his, df.cate_his, df.cate_id)]
    df["brand_affinity"] = [_affinity(b, h, t) for b, h, t in
                            zip(df.btag_his, df.brand_his, df.brand)]
    w = config.FUSION_WEIGHTS
    df["engagement_score"] = (w["click"] * df.clk + w["cate"] * df.cate_affinity
                              + w["brand"] * df.brand_affinity)
    return df


def price_edges(train):
    """Price tier boundaries, fitted on train only (one price per ad)."""
    prices = train.drop_duplicates("adgroup_id").price
    return np.quantile(prices, [0.25, 0.5, 0.75])


TIERS = ["budget", "lower-mid", "upper-mid", "premium"]


def add_ad_text(df, edges):
    """Template text from ad attributes only (no user data, no label)."""
    tiers = np.searchsorted(edges, df.price.to_numpy(), side="right")
    df["ad_text"] = [
        f"A {TIERS[t]} product in category {c}, "
        + (f"from brand {b}, " if b != 0 else "from an unknown brand, ")
        + f"sold by advertiser {a} under campaign {k}."
        for t, c, b, a, k in zip(tiers, df.cate_id, df.brand,
                                 df.customer, df.campaign_id)]
    return df
