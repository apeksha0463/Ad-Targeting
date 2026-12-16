"""Day 11 data_pipeline tests: cleaning, chronological split, cold-start isolation.

Runs the real pipeline on small synthetic raw CSVs, so it needs no download.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from data_pipeline import build_day11, clean, split, synthetic, verify_day11


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("day11")
    raw = synthetic.write_raw(root / "raw", n_rows=3000, seed=7)
    out = root / "out"
    stats = build_day11.run(raw, out, fraction=1.0, seed=42, val_fraction=0.1,
                            report_path=root / "report.md")
    return out, stats, root


def test_verify_day11_passes(built):
    out, _, _ = built
    results = verify_day11.run_checks(verify_day11.load(out))
    failed = [r for r in results if not r[1]]
    assert not failed, failed
    assert verify_day11.main(["--data-dir", str(out)]) == 0


def test_zero_null_ids(built):
    out, _, _ = built
    for name in ("train", "val", "test"):
        df = pd.read_parquet(out / f"{name}.parquet")
        assert df[verify_day11.ID_COLS].isna().sum().sum() == 0


def test_chronological_order(built):
    out, _, _ = built
    tr, va, te = (pd.read_parquet(out / f"{n}.parquet").event_idx for n in ("train", "val", "test"))
    assert tr.max() < va.min() < te.min()


def test_cold_items_isolated(built):
    out, stats, _ = built
    train_ads = set(pd.read_parquet(out / "train.parquet").adgroup_id)
    test_cold = pd.read_parquet(out / "test_cold.parquet")
    assert len(test_cold) > 0, "synthetic day 8 should contain new ads"
    assert not set(test_cold.adgroup_id) & train_ads
    assert set(pd.read_parquet(out / "test_warm.parquet").adgroup_id) <= train_ads
    assert stats["cold_start"]["test"]["cold_rows"] == len(test_cold)


def test_cleaning_counts_dirty_rows(built):
    _, stats, _ = built
    rep = stats["cleaning"]["days_1_7"]
    assert rep["dropped_null_id"] == 1
    assert rep["dropped_duplicates"] == 1
    assert rep["filled_brand_unknown"] == 1


def test_report_has_counts_coverage_and_seed(built):
    _, stats, root = built
    text = (root / "report.md").read_text()
    assert "sampling seed" in text and "**42**" in text
    assert "join coverage" in text.lower()
    assert f"{stats['splits']['train']['rows']:,}" in text
    json.dumps(stats)  # stats must be JSON-serialisable


def test_embeddings_fixed_dim_and_normalised(built):
    out, _, _ = built
    ads = pd.read_parquet(out / "ads.parquet")
    lens = ads.embedding.map(len)
    assert (lens == 64).all()
    norms = ads.embedding.map(lambda v: float((v ** 2).sum()) ** 0.5)
    assert norms.between(0.99, 1.01).all()


def test_verify_detects_leak(built, tmp_path):
    out, _, _ = built
    t = verify_day11.load(out)
    # put a train ad into the cold file -> the check must fail
    bad = pd.concat([t["test_cold"], t["train"].head(1)], ignore_index=True)
    t["test_cold"] = bad
    names = {n for n, ok, _ in verify_day11.run_checks(t) if not ok}
    assert "test_cold: no cold item in train" in names


def test_verify_detects_time_overlap(built):
    out, _, _ = built
    t = verify_day11.load(out)
    t["val"] = t["val"].assign(event_idx=t["val"].event_idx - 10**6)
    names = {n for n, ok, _ in verify_day11.run_checks(t) if not ok}
    assert "chronological: train.max < val.min" in names


def test_split_helpers():
    d = pd.DataFrame({"event_idx": range(10), "adgroup_id": [1] * 5 + [2] * 5, "userid": 1})
    t8 = pd.DataFrame({"event_idx": [20, 21], "adgroup_id": [1, 3], "userid": 1})
    tr, va, te = split.chronological_split(d, t8, 0.2)
    assert len(tr) == 8 and len(va) == 2
    warm, cold = split.isolate_cold(tr, te)
    assert list(warm.adgroup_id) == [1] and list(cold.adgroup_id) == [3]


def test_clean_rejects_missing_columns():
    with pytest.raises(ValueError):
        clean.clean(pd.DataFrame({"clk": [0], "event_idx": [0]}))
