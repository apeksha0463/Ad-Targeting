"""Day 11 pipeline: raw CSV -> clean -> sample -> chronological split -> features
-> multi-modal fusion -> cold-start isolation -> data/day11/ + data report.

    python -m data_pipeline.build_day11                      # 5% users, seed 42
    python -m data_pipeline.verify_day11                     # checks the output

Outputs in --out-dir (default data/day11):
  train.parquet  val.parquet  test.parquet           chronological splits
  val_warm / val_cold / test_warm / test_cold.parquet  cold items isolated
  ads.parquet     ad catalog: metadata, ad_text, embedding, in_train, exposure
  users.parquet   user profiles seen in train
  stats.json      every count that goes into docs/day11_data_report.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import clean as cl
from . import config, features, fusion, split


def run(raw_dir, out_dir, fraction=config.USER_FRACTION, seed=config.SEED,
        val_fraction=config.VALID_FRACTION, report_path=None):
    raw, out = Path(raw_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. read + sample users (same hash for both files) + event_idx
    # one pass over each file; test rows are numbered after every train.csv row
    days17, n17 = cl.read_sampled(raw / "train.csv", fraction, seed, offset=0)
    day8, n8 = cl.read_sampled(raw / "test.csv", fraction, seed, offset=n17)

    # 2. cleaning
    days17, rep17 = cl.clean(days17, "days_1_7")
    day8, rep8 = cl.clean(day8, "day_8")

    # 3. chronological split
    train, val, test = split.chronological_split(days17, day8, val_fraction)

    # 4. features (price edges fitted on train only)
    edges = features.price_edges(train)
    splits = {}
    for name, df in (("train", train), ("val", val), ("test", test)):
        df = features.parse_histories(df)
        df = features.add_engagement_score(df)
        df = features.add_ad_text(df, edges)
        df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
        splits[name] = df

    # 5. multi-modal fusion (catalog + embeddings fitted on train ads)
    ads = fusion.build_ad_catalog(splits["train"], [splits["val"], splits["test"]], edges)
    ads, emb_info = fusion.add_embeddings(ads, seed=seed)
    users = fusion.build_user_table(splits["train"])
    flags = {}
    for name, df in splits.items():
        df["user_in_train"] = df.userid.isin(set(users.userid))
        df["ad_in_train"] = df.adgroup_id.isin(set(ads.loc[ads.in_train, "adgroup_id"]))
        flags[name] = df

    # 6. write splits + cold-start isolation
    for name, df in flags.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    cold = {}
    for name in ("val", "test"):
        warm, cold_df = split.isolate_cold(flags["train"], flags[name])
        warm.to_parquet(out / f"{name}_warm.parquet", index=False)
        cold_df.to_parquet(out / f"{name}_cold.parquet", index=False)
        cold[name] = split.cold_stats(flags["train"], flags[name])
        cold[name].update(warm_rows=len(warm), cold_rows=len(cold_df))
    ads.to_parquet(out / "ads.parquet", index=False)
    users.to_parquet(out / "users.parquet", index=False)

    stats = {
        "dataset": config.REPO_ID,
        "sampling": {"unit": "userid (hash)", "user_fraction": fraction, "seed": seed,
                     "val_fraction": val_fraction},
        "raw_rows": {"train.csv (days 1-7)": n17, "test.csv (day 8)": n8},
        "cleaning": {"days_1_7": rep17, "day_8": rep8},
        "splits": {n: {"rows": int(len(d)), "users": int(d.userid.nunique()),
                       "ads": int(d.adgroup_id.nunique()), "ctr": round(float(d.clk.mean()), 5),
                       "event_idx_min": int(d.event_idx.min()),
                       "event_idx_max": int(d.event_idx.max())}
                   for n, d in flags.items() if len(d)},
        "cold_start": cold,
        "catalog": {"ads_total": int(len(ads)), "ads_in_train": int(ads.in_train.sum()),
                    "users_in_train": int(len(users)), **emb_info},
        "join_coverage": {n: fusion.join_coverage(d, users, ads) for n, d in flags.items()},
        "price_edges": [round(float(e), 6) for e in edges],
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    if report_path:
        from .report_day11 import write_report
        write_report(stats, report_path)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/day11")
    ap.add_argument("--fraction", type=float, default=config.USER_FRACTION)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--val-fraction", type=float, default=config.VALID_FRACTION)
    ap.add_argument("--report", default="docs/day11_data_report.md",
                    help="where to write the markdown report ('' to skip)")
    a = ap.parse_args(argv)
    stats = run(a.raw_dir, a.out_dir, a.fraction, a.seed, a.val_fraction, a.report or None)
    print(json.dumps(stats["splits"], indent=2))
    print(json.dumps(stats["cold_start"], indent=2))


if __name__ == "__main__":
    main()
