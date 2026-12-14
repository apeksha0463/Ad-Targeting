"""Export train-only vertex/edge CSVs in the Neptune Gremlin bulk-load format.

    python -m retrieval.neptune_export [--data-dir data/day11] [--out data/neptune]

Only train.parquet is read, so no val/test interaction (and no cold item)
can reach the graph. The guard below also checks event_idx against val.

Vertices (~label):  user, ad, category, brand, advertiser
Edges (~label):     user -impressed-> ad   (impressions:Int, clicks:Int)
                    ad   -in_category-> category
                    ad   -has_brand->   brand       (brand 0 = unknown is skipped)
                    ad   -by_advertiser-> advertiser
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

USER_PROPS = {"age_level": "Int", "final_gender_code": "Int", "cms_segid": "Int",
              "cms_group_id": "Int", "pvalue_level": "Int", "shopping_level": "Int",
              "occupation": "Int", "new_user_class_level": "Int"}
AD_PROPS = {"price": "Double", "campaign_id": "Int"}


def vid(kind, value):
    return f"{kind}:{int(value)}"


def _typed(df, types):
    return df.rename(columns={c: f"{c}:{t}" for c, t in types.items()})


def build(train):
    """Return {file name: dataframe} for the given train interactions."""
    users = (train.sort_values("event_idx").drop_duplicates("userid", keep="last")
             [["userid", *USER_PROPS]])
    users = _typed(users.assign(**{"~id": users.userid.map(lambda v: vid("user", v)),
                                   "~label": "user"}).drop(columns="userid"), USER_PROPS)

    ad_meta = train.drop_duplicates("adgroup_id")[["adgroup_id", "cate_id", "brand",
                                                    "customer", "price", "campaign_id"]]
    ads = ad_meta[["adgroup_id", *AD_PROPS]]
    ads = _typed(ads.assign(**{"~id": ads.adgroup_id.map(lambda v: vid("ad", v)),
                               "~label": "ad"}).drop(columns="adgroup_id"), AD_PROPS)

    def simple(col, kind, skip_zero=False):
        vals = ad_meta[col].drop_duplicates()
        if skip_zero:
            vals = vals[vals != 0]
        return pd.DataFrame({"~id": vals.map(lambda v: vid(kind, v)), "~label": kind})

    cats = simple("cate_id", "category")
    brands = simple("brand", "brand", skip_zero=True)
    advs = simple("customer", "advertiser")

    imp = (train.groupby(["userid", "adgroup_id"]).clk
           .agg(impressions="size", clicks="sum").reset_index())
    e_imp = pd.DataFrame({
        "~from": imp.userid.map(lambda v: vid("user", v)),
        "~to": imp.adgroup_id.map(lambda v: vid("ad", v)),
        "~label": "impressed",
        "impressions:Int": imp.impressions, "clicks:Int": imp.clicks})

    def link(col, kind, label, skip_zero=False):
        m = ad_meta if not skip_zero else ad_meta[ad_meta[col] != 0]
        return pd.DataFrame({"~from": m.adgroup_id.map(lambda v: vid("ad", v)),
                             "~to": m[col].map(lambda v: vid(kind, v)), "~label": label})

    edges = {"edges_impressed.csv": e_imp,
             "edges_in_category.csv": link("cate_id", "category", "in_category"),
             "edges_has_brand.csv": link("brand", "brand", "has_brand", skip_zero=True),
             "edges_by_advertiser.csv": link("customer", "advertiser", "by_advertiser")}
    for name, e in edges.items():
        e.insert(0, "~id", [f"{name[6:-4]}:{i}" for i in range(len(e))])

    def first(df):  # ~id, ~label first, as Neptune expects
        lead = [c for c in ("~id", "~from", "~to", "~label") if c in df.columns]
        return df[lead + [c for c in df.columns if c not in lead]]

    files = {"vertices_user.csv": users, "vertices_ad.csv": ads,
             "vertices_category.csv": cats, "vertices_brand.csv": brands,
             "vertices_advertiser.csv": advs, **edges}
    return {k: first(v).reset_index(drop=True) for k, v in files.items()}


def export(data_dir, out_dir):
    d, out = Path(data_dir), Path(out_dir)
    train = pd.read_parquet(d / "train.parquet")
    if (d / "val.parquet").exists():   # train-only guard
        val_min = pd.read_parquet(d / "val.parquet", columns=["event_idx"]).event_idx.min()
        if not train.event_idx.max() < val_min:
            raise SystemExit("train overlaps val in time: refusing to export")
    out.mkdir(parents=True, exist_ok=True)
    files = build(train)
    for name, df in files.items():
        df.to_csv(out / name, index=False)
    manifest = {
        "source": "train.parquet only",
        "train_rows": int(len(train)),
        "train_event_idx_max": int(train.event_idx.max()),
        "vertices": int(sum(len(v) for k, v in files.items() if k.startswith("vertices"))),
        "edges": int(sum(len(v) for k, v in files.items() if k.startswith("edges"))),
        "files": {k: len(v) for k, v in files.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/day11")
    ap.add_argument("--out", default="data/neptune")
    a = ap.parse_args(argv)
    print(json.dumps(export(a.data_dir, a.out), indent=2))


if __name__ == "__main__":
    main()
