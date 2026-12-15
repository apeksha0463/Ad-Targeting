"""Export train-only vertex/edge CSVs in the Neptune Gremlin bulk-load format.

    python -m retrieval.neptune_export [--data-dir data/day11] [--out data/neptune]

Interactions (impressed edges) come from train.parquet ONLY, so no val/test
behaviour can reach the graph; the guard below also checks event_idx against val.

Cold-start ads (in val/test, never in train) are added as ad vertices with
is_cold_start=true and ONLY their metadata edges (category, brand, advertiser),
exactly like the Day 8 lab's cold-start movies: zero impressed edges, so they
are reachable through the knowledge-graph path user -> ad -> category <- cold ad.
Use --no-cold to leave them out.

Vertices (~label):  user, ad (is_cold_start:Bool), category, brand, advertiser
Edges (~label):     user -impressed-> ad   (impressions:Int, clicks:Int)   train only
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
AD_PROPS = {"price": "Double", "campaign_id": "Int", "is_cold_start": "Bool"}
AD_META = ["adgroup_id", "cate_id", "brand", "customer", "price", "campaign_id"]


def vid(kind, value):
    return f"{kind}:{int(value)}"


def _typed(df, types):
    return df.rename(columns={c: f"{c}:{t}" for c, t in types.items()})


def build(train, cold_ads=None):
    """Return {file name: dataframe}. Interactions from train only; cold_ads
    (metadata rows of ads never seen in train) add metadata-only ad vertices."""
    users = (train.sort_values("event_idx").drop_duplicates("userid", keep="last")
             [["userid", *USER_PROPS]])
    users = _typed(users.assign(**{"~id": users.userid.map(lambda v: vid("user", v)),
                                   "~label": "user"}).drop(columns="userid"), USER_PROPS)

    ad_meta = train.drop_duplicates("adgroup_id")[AD_META].assign(is_cold_start=False)
    if cold_ads is not None and len(cold_ads):
        cold = cold_ads.drop_duplicates("adgroup_id")[AD_META]
        cold = cold[~cold.adgroup_id.isin(ad_meta.adgroup_id)].assign(is_cold_start=True)
        ad_meta = pd.concat([ad_meta, cold], ignore_index=True)
    ad_meta["is_cold_start"] = ad_meta.is_cold_start.map({True: "true", False: "false"})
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


def cold_ad_metadata(d):
    """Metadata (no labels, no users) of ads in val/test that never appear in train."""
    parts = [pd.read_parquet(d / f"{n}_cold.parquet", columns=AD_META)
             for n in ("val", "test") if (d / f"{n}_cold.parquet").exists()]
    return pd.concat(parts, ignore_index=True) if parts else None


def export(data_dir, out_dir, include_cold=True):
    d, out = Path(data_dir), Path(out_dir)
    train = pd.read_parquet(d / "train.parquet")
    if (d / "val.parquet").exists():   # train-only guard
        val_min = pd.read_parquet(d / "val.parquet", columns=["event_idx"]).event_idx.min()
        if not train.event_idx.max() < val_min:
            raise SystemExit("train overlaps val in time: refusing to export")
    out.mkdir(parents=True, exist_ok=True)
    files = build(train, cold_ad_metadata(d) if include_cold else None)
    for name, df in files.items():
        df.to_csv(out / name, index=False)
    manifest = {
        "source": "interactions from train.parquet only; cold ads as metadata-only vertices",
        "cold_ads": int((files["vertices_ad.csv"]["is_cold_start:Bool"] == "true").sum()),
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
    ap.add_argument("--no-cold", action="store_true", help="leave cold-start ads out")
    a = ap.parse_args(argv)
    print(json.dumps(export(a.data_dir, a.out, include_cold=not a.no_cold), indent=2))


if __name__ == "__main__":
    main()
