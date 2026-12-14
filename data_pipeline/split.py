"""Chronological train/val/test split and cold-start isolation.

* train = the first (1 - VALID_FRACTION) of days 1-7, ordered by event_idx
* val   = the last VALID_FRACTION of days 1-7
* test  = day 8 (test.csv)

So ``train.event_idx.max() < val.event_idx.min()`` and
``val.event_idx.max() < test.event_idx.min()`` always hold.

Cold items are ads (adgroup_id) that never appear in train. They are written to
separate ``*_cold`` files so warm-item models never see them through an id map,
and so cold-start methods can be evaluated on their own.
"""
from __future__ import annotations

import pandas as pd

ITEM_KEY = "adgroup_id"
USER_KEY = "userid"


def chronological_split(days_1_7, day_8, val_fraction):
    """Return train, val, test ordered by event_idx with no time overlap."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    pool = days_1_7.sort_values("event_idx", kind="stable").reset_index(drop=True)
    cut = int(round(len(pool) * (1 - val_fraction)))
    train = pool.iloc[:cut].reset_index(drop=True)
    val = pool.iloc[cut:].reset_index(drop=True)
    test = day_8.sort_values("event_idx", kind="stable").reset_index(drop=True)
    if len(train) and len(val) and len(test):
        assert train.event_idx.max() < val.event_idx.min() < test.event_idx.min()
    return train, val, test


def isolate_cold(train, df, key=ITEM_KEY):
    """Split df into (warm, cold): cold rows have a key that is not in train."""
    seen = pd.Index(train[key].unique())
    is_warm = df[key].isin(seen)
    return df[is_warm].reset_index(drop=True), df[~is_warm].reset_index(drop=True)


def cold_stats(train, df):
    """Counts of cold items/users of df relative to train."""
    seen_items = set(train[ITEM_KEY])
    seen_users = set(train[USER_KEY])
    items = set(df[ITEM_KEY])
    users = set(df[USER_KEY])
    cold_rows = ~df[ITEM_KEY].isin(seen_items)
    return {
        "items": len(items),
        "cold_items": len(items - seen_items),
        "cold_item_rows": int(cold_rows.sum()),
        "cold_item_row_pct": round(100 * float(cold_rows.mean()), 2) if len(df) else 0.0,
        "users": len(users),
        "cold_users": len(users - seen_users),
    }
