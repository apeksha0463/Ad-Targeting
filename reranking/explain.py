"""Plain-language reasons for why an ad is in a user's list."""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from .bias_audit import TAU


def _n(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def reasons(ad, base_rank, final_rank, cate_hist, brand_hist, global_ctr):
    """List of short sentences for one ranked ad.

    ad: mapping with cate_id, brand, customer, train_impressions, train_clicks, propensity
    cate_hist / brand_hist: the user's behaviour history (lists of ids)
    """
    out = []
    cc, bc = Counter(cate_hist), Counter(brand_hist)
    if cc.get(ad["cate_id"]):
        out.append(f"You interacted with category {ad['cate_id']} {_n(cc[ad['cate_id']], 'time')} recently")
    if ad["brand"] != 0 and bc.get(ad["brand"]):
        out.append(f"You interacted with brand {ad['brand']} {_n(bc[ad['brand']], 'time')}")
    imp, clk = int(ad["train_impressions"]), int(ad["train_clicks"])
    if imp == 0:
        out.append("New ad with no training history: ranked from the global click rate")
    else:
        ctr = clk / imp
        rel = "above" if ctr > global_ctr else "below"
        out.append(f"Clicked {clk} of {imp} times in training ({ctr:.1%}, {rel} the {global_ctr:.1%} average)")
    if ad["propensity"] <= TAU:
        out.append("Rarely shown ad: boosted when exposure debiasing is on")
    if final_rank < base_rank:
        out.append(f"Moved up {_n(base_rank - final_rank, 'place')} by reranking")
    elif final_rank > base_rank:
        out.append(f"Moved down {_n(final_rank - base_rank, 'place')} to make room for variety")
    return out


def log_event(log_dir, name, record):
    """Append one JSON line to <log_dir>/<name>.jsonl (exposure or feedback)."""
    p = Path(log_dir)
    p.mkdir(parents=True, exist_ok=True)
    rec = {"ts": round(time.time(), 3), **record}
    with open(p / f"{name}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec
