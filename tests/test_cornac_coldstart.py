"""Cornac loader tests: cold items never reach iid_map; MostPop smoke baseline runs."""
from __future__ import annotations

import json

import pytest

cornac = pytest.importorskip("cornac")

from data_pipeline import build_day11, synthetic  # noqa: E402
from models import cornac_data, mostpop_smoke  # noqa: E402


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    root = tmp_path_factory.mktemp("cornac")
    raw = synthetic.write_raw(root / "raw", n_rows=3000, seed=11)
    build_day11.run(raw, root / "day11", fraction=1.0, seed=42, val_fraction=0.1)
    return root / "day11", cornac_data.load_uir(root / "day11")


def test_from_splits_builds_all_sets(splits):
    _, (train, val, test) = splits
    bm = cornac_data.base_method(train, val, test)
    assert bm.train_set is not None and bm.val_set is not None and bm.test_set is not None
    assert bm.train_set.num_items == len({i for _, i, _ in train})


def test_unseen_cold_items_absent_from_iid_map(splits):
    _, (train, val, test) = splits
    cold = cornac_data.cold_items(train, test) | cornac_data.cold_items(train, val)
    assert cold, "synthetic test split must contain unseen ads"
    bm = cornac_data.base_method(train, val, test)
    iid_map = bm.train_set.iid_map
    assert not cold & set(iid_map), "cold items leaked into train iid_map"
    # with exclude_unknowns, test/val only reference train items
    inv = {v: k for k, v in bm.global_iid_map.items()}
    for ds in (bm.test_set, bm.val_set):
        assert {inv[i] for i in set(ds.uir_tuple[1])} <= set(iid_map)


def test_cold_items_match_cold_parquet(splits):
    import pandas as pd
    d, (train, _, test) = splits
    cold_file = set(pd.read_parquet(d / "test_cold.parquet").adgroup_id.astype(str))
    assert cornac_data.cold_items(train, test) == cold_file


def test_click_is_positive_rating():
    import pandas as pd
    df = pd.DataFrame({"userid": [1, 1, 1], "adgroup_id": [5, 5, 6], "clk": [0, 1, 0]})
    uir = dict(((u, i), r) for u, i, r in cornac_data.to_uir(df))
    assert uir[("1", "5")] == cornac_data.RATING_CLICK
    assert uir[("1", "6")] == cornac_data.RATING_IMPRESSION


def test_mostpop_smoke_logs_val_baseline(splits, tmp_path):
    d, _ = splits
    out = tmp_path / "mostpop.json"
    res = mostpop_smoke.main(["--data-dir", str(d), "--out", str(out)])
    saved = json.loads(out.read_text())
    assert saved["split"] == "val"
    assert {"Recall@10", "NDCG@10", "AUC"} <= set(saved["metrics"])
    assert 0.0 <= res["metrics"]["AUC"] <= 1.0
