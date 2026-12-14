"""Reproducible cleaning of the raw TaobaoAd_x1 CSVs.

Every step is deterministic (no randomness except the seeded user sample), and
every row that is dropped or repaired is counted in the returned report so the
numbers can go into docs/day11_data_report.md.

TaobaoAd_x1 has no timestamp column. Train is days 1-7 and test is day 8, so we
give every row an ``event_idx``: its position in train.csv, and for test.csv
its position plus the number of rows in train.csv. That keeps all of day 8
strictly after days 1-7. Within days 1-7 the file order is the only ordering we
have, so it is used as a proxy for time (stated as a limitation in the report).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, features

ID_COLS = ["userid", "adgroup_id", "cate_id", "campaign_id", "customer"]
INT_COLS = ID_COLS + ["brand", "clk", "pid", "btag", "cms_segid", "cms_group_id",
                      "final_gender_code", "age_level", "pvalue_level",
                      "shopping_level", "occupation", "new_user_class_level"]
RAW_COLS = ["clk", "btag_his", "cate_his", "brand_his", "userid", "cms_segid",
            "cms_group_id", "final_gender_code", "age_level", "pvalue_level",
            "shopping_level", "occupation", "new_user_class_level", "adgroup_id",
            "cate_id", "campaign_id", "customer", "brand", "price", "pid", "btag"]


def count_rows(path, chunksize=1_000_000):
    """Number of data rows in a CSV, read in chunks so memory stays flat."""
    return sum(len(c) for c in pd.read_csv(path, usecols=[0], chunksize=chunksize))


def read_sampled(path, fraction, seed, offset=0, chunksize=500_000):
    """Read a raw CSV, keep a seeded hash sample of users and attach event_idx.

    Returns (sampled dataframe, total rows in the file).
    """
    from .prepare import keep_user

    parts, total = [], 0
    for chunk in pd.read_csv(path, chunksize=chunksize,
                             dtype={k: "string" for k in features.SEQ_COLS}):
        chunk["event_idx"] = np.arange(total, total + len(chunk), dtype=np.int64) + offset
        total += len(chunk)
        uid = pd.to_numeric(chunk["userid"], errors="coerce")
        mask = uid.notna()
        keep = pd.Series(False, index=chunk.index)
        keep[mask] = keep_user(uid[mask].astype("int64"), fraction, seed)
        # rows with a null userid are kept so the cleaning step can count them
        parts.append(chunk[keep | ~mask])
    return pd.concat(parts, ignore_index=True), total


def clean(df, name="split"):
    """Drop/repair bad rows. Returns (clean dataframe, report dict)."""
    rep = {"rows_in": int(len(df))}
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing raw columns {missing}")

    df = df.copy()
    for c in ID_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    null_id = df[ID_COLS].isna().any(axis=1)
    rep["dropped_null_id"] = int(null_id.sum())
    df = df[~null_id]

    df["clk"] = pd.to_numeric(df["clk"], errors="coerce")
    bad_label = ~df["clk"].isin([0, 1])
    rep["dropped_bad_label"] = int(bad_label.sum())
    df = df[~bad_label]

    # brand 0 already means "unknown" in this dataset, so a missing brand joins it
    df["brand"] = pd.to_numeric(df["brand"], errors="coerce")
    rep["filled_brand_unknown"] = int(df["brand"].isna().sum())
    df["brand"] = df["brand"].fillna(0)

    for c in INT_COLS:
        if c not in ID_COLS + ["brand", "clk"]:
            v = pd.to_numeric(df[c], errors="coerce")
            rep.setdefault("filled_profile_unknown", 0)
            rep["filled_profile_unknown"] += int(v.isna().sum())
            df[c] = v.fillna(0)
    for c in INT_COLS:
        df[c] = df[c].astype("int64")

    price = pd.to_numeric(df["price"], errors="coerce")
    rep["price_out_of_range"] = int(((price < 0) | (price > 1)).sum())
    rep["price_missing"] = int(price.isna().sum())
    df["price"] = price.clip(0, 1).fillna(price.median() if price.notna().any() else 0.0)

    dup = df.duplicated(subset=RAW_COLS, keep="first")
    rep["dropped_duplicates"] = int(dup.sum())
    df = df[~dup]

    df = df.sort_values("event_idx", kind="stable").reset_index(drop=True)
    rep["rows_out"] = int(len(df))
    return df, rep
