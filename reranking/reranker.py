"""Skeleton propensity-aware reranker that honours the frozen contract.

final_score = score / propensity ** beta
beta = 0 keeps the model order; beta > 0 lifts rarely exposed (tail) ads.
The full reranker (diversity, advertiser caps) is a Day 12-14 deliverable.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .bias_audit import TAU
from .contract import RankedAd, RerankRequest, RerankResponse

PROPENSITIES = Path(__file__).with_name("propensities.json")


@lru_cache(maxsize=2)
def load_propensities(path=str(PROPENSITIES)):
    d = json.loads(Path(path).read_text())
    return {int(k): float(v) for k, v in d["propensities"].items()}, float(d.get("default", TAU))


def rerank(req: RerankRequest, propensities=None, default=TAU, beta=0.5) -> RerankResponse:
    if propensities is None:
        propensities, default = load_propensities()
    rows = []
    for c in req.candidates:
        p = max(propensities.get(int(c.adgroup_id), default), TAU)
        rows.append((c.score / p ** beta, c, p))
    rows.sort(key=lambda r: (-r[0], r[1].adgroup_id))
    items = tuple(RankedAd(adgroup_id=c.adgroup_id, rank=i + 1, base_score=c.score,
                           propensity=p, final_score=s)
                  for i, (s, c, p) in enumerate(rows[: req.k]))
    return RerankResponse(userid=req.userid, items=items, reranker=f"ips_beta{beta}")
