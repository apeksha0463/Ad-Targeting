"""Small synthetic raw CSVs with the exact TaobaoAd_x1 schema.

For tests and local smoke runs of retrieval/ only. These are NOT real data and
no reported number comes from them.

    python -m data_pipeline.synthetic --out data/synthetic_raw --rows 4000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_raw(n_rows, seed=0, user_range=(1, 300), ad_range=(1, 400), dirty=False):
    rng = np.random.default_rng(seed)
    ads = rng.integers(*ad_range, size=n_rows)
    hist = lambda vals: "^".join(str(int(v)) for v in vals)
    lens = rng.integers(0, 8, size=n_rows)
    df = pd.DataFrame({
        "clk": rng.binomial(1, 0.08, n_rows),
        "btag_his": [hist(rng.integers(1, 5, k)) for k in lens],
        "cate_his": [hist(rng.integers(1, 40, k)) for k in lens],
        "brand_his": [hist(rng.integers(0, 60, k)) for k in lens],
        "userid": rng.integers(*user_range, size=n_rows),
        "cms_segid": rng.integers(0, 10, n_rows),
        "cms_group_id": rng.integers(0, 13, n_rows),
        "final_gender_code": rng.integers(1, 3, n_rows),
        "age_level": rng.integers(0, 7, n_rows),
        "pvalue_level": rng.integers(0, 4, n_rows),
        "shopping_level": rng.integers(1, 4, n_rows),
        "occupation": rng.integers(0, 2, n_rows),
        "new_user_class_level": rng.integers(0, 5, n_rows),
        "adgroup_id": ads,
        "cate_id": ads % 40 + 1,
        "campaign_id": ads // 3 + 1,
        "customer": ads // 5 + 1,
        "brand": np.where(ads % 4 == 0, 0, ads % 60),
        "price": ((ads % 97) + 1) / 98.0,
        "pid": rng.integers(0, 2, n_rows),
        "btag": np.ones(n_rows, dtype=int),
    })
    if dirty:  # rows the cleaner must drop or repair
        df = df.astype({"userid": "object", "brand": "object"})
        df.loc[0, "userid"] = None
        df.loc[1, "brand"] = None
        df = pd.concat([df, df.iloc[[5]]], ignore_index=True)  # exact duplicate
    return df


def write_raw(out, n_rows=4000, seed=0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # day 8 introduces new ads (ids above the train range) so cold items exist
    make_raw(n_rows, seed, dirty=True).to_csv(out / "train.csv", index=False)
    make_raw(n_rows // 6, seed + 1, ad_range=(1, 480)).to_csv(out / "test.csv", index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_raw")
    ap.add_argument("--rows", type=int, default=4000)
    a = ap.parse_args()
    print("wrote", write_raw(a.out, a.rows))
