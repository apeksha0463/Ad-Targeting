"""Automated Day 11 data checks. Exit code 0 only if every check passes.

    python -m data_pipeline.verify_day11 [--data-dir data/day11]

Checks:
  * 0 null IDs in every split
  * train.event_idx.max < val.event_idx.min < test.event_idx.min (chronological)
  * cold items isolated: *_cold ads never in train, *_warm ads always in train,
    warm + cold rows = the whole split
  * ads.in_train == the set of ads in train
  * no row appears in two splits
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ID_COLS = ["row_id", "event_idx", "userid", "adgroup_id", "cate_id", "campaign_id",
           "customer", "brand"]
SPLITS = ["train", "val", "test"]


def load(data_dir):
    d = Path(data_dir)
    names = SPLITS + ["val_warm", "val_cold", "test_warm", "test_cold"]
    cols = ID_COLS + ["clk"]
    out = {n: pd.read_parquet(d / f"{n}.parquet", columns=cols) for n in names}
    out["ads"] = pd.read_parquet(d / "ads.parquet", columns=["adgroup_id", "in_train"])
    return out


def run_checks(t):
    """Return a list of (check name, passed, detail)."""
    res = []
    for n in SPLITS + ["val_warm", "val_cold", "test_warm", "test_cold"]:
        nulls = int(t[n][ID_COLS].isna().sum().sum())
        res.append((f"{n}: 0 null IDs", nulls == 0, f"{nulls} nulls in {len(t[n]):,} rows"))
    for n in SPLITS:
        res.append((f"{n}: not empty", len(t[n]) > 0, f"{len(t[n]):,} rows"))

    tr, va, te = (t[n].event_idx for n in SPLITS)
    res.append(("chronological: train.max < val.min", tr.max() < va.min(),
                f"{tr.max()} < {va.min()}"))
    res.append(("chronological: val.max < test.min", va.max() < te.min(),
                f"{va.max()} < {te.min()}"))
    res.append(("chronological: train.max < val.min < test.min",
                tr.max() < va.min() < te.min(), f"{tr.max()} < {va.min()} < {te.min()}"))

    seen = set(t["train"].adgroup_id)
    for n in ("val", "test"):
        cold, warm = t[f"{n}_cold"], t[f"{n}_warm"]
        leaked = len(set(cold.adgroup_id) & seen)
        res.append((f"{n}_cold: no cold item in train", leaked == 0,
                    f"{leaked} of {cold.adgroup_id.nunique():,} cold ads found in train"))
        missing = len(set(warm.adgroup_id) - seen)
        res.append((f"{n}_warm: every item in train", missing == 0, f"{missing} unseen ads"))
        parts = sorted(pd.concat([warm.event_idx, cold.event_idx]).tolist())
        res.append((f"{n}: warm + cold == {n}", parts == sorted(t[n].event_idx.tolist()),
                    f"{len(warm):,} + {len(cold):,} vs {len(t[n]):,}"))

    in_train = set(t["ads"].loc[t["ads"].in_train, "adgroup_id"])
    res.append(("ads.in_train == ads in train", in_train == seen,
                f"{len(in_train):,} vs {len(seen):,}"))

    ev = pd.concat([t[n].event_idx for n in SPLITS])
    res.append(("no row in two splits", ev.is_unique, f"{ev.duplicated().sum()} duplicates"))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/day11")
    a = ap.parse_args(argv)
    if not (Path(a.data_dir) / "train.parquet").exists():
        print(f"{a.data_dir}/train.parquet not found: run python -m data_pipeline.build_day11")
        return 2
    results = run_checks(load(a.data_dir))
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
