"""Cornac data loader for the Day 11 chronological splits.

    from models import cornac_data
    splits = cornac_data.load_uir("data/day11")
    bm = cornac_data.base_method(*splits)          # BaseMethod.from_splits

Feedback is implicit: every (user, ad) impression is an observation with
rating 1.0, a click raises it to 2.0. With rating_threshold=2.0 only clicks
count as positives in ranking metrics, while the item map contains every ad
shown in train.

exclude_unknowns=True means val/test rows whose user or ad is not in train
are dropped, so cold items never enter train_set.iid_map. Cold items are
handled by models/coldstart.py on data/day11/*_cold.parquet instead.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RATING_IMPRESSION = 1.0
RATING_CLICK = 2.0
RATING_THRESHOLD = RATING_CLICK


def to_uir(df):
    """(userid, adgroup_id, rating) triplets as strings, one per user-ad pair."""
    g = df.groupby(["userid", "adgroup_id"], sort=True).clk.max().reset_index()
    ratings = RATING_IMPRESSION + (RATING_CLICK - RATING_IMPRESSION) * g.clk
    return list(zip(g.userid.astype(str), g.adgroup_id.astype(str), ratings.astype(float)))


def load_uir(data_dir="data/day11", max_users=None, seed=42):
    """Return (train, val, test) UIR lists from the Day 11 parquet splits."""
    d = Path(data_dir)
    cols = ["userid", "adgroup_id", "clk"]
    frames = [pd.read_parquet(d / f"{n}.parquet", columns=cols) for n in ("train", "val", "test")]
    if max_users:  # optional user subsample for quick smoke runs
        users = pd.Series(frames[0].userid.unique())
        keep = set(users.sample(min(max_users, len(users)), random_state=seed))
        frames = [f[f.userid.isin(keep)] for f in frames]
    return tuple(to_uir(f) for f in frames)


def base_method(train, val, test, seed=42, verbose=False):
    """cornac BaseMethod built with from_splits (unknown users/items excluded)."""
    from cornac.eval_methods import BaseMethod

    return BaseMethod.from_splits(train_data=train, test_data=test, val_data=val,
                                  rating_threshold=RATING_THRESHOLD, exclude_unknowns=True,
                                  seed=seed, verbose=verbose)


def cold_items(train, other):
    """Item ids in `other` that never appear in `train` (UIR lists)."""
    return {i for _, i, _ in other} - {i for _, i, _ in train}
