"""Reranking policies: IPS with clipping, MMR diversity, advertiser caps, novelty.

All policies take a candidate table (one row per ad for one user) with columns
adgroup_id, score, cate_id, brand, customer, price, train_impressions, propensity
and return it re-ordered. `rerank_pipeline` chains them and returns a contract
RerankResponse, so the app never depends on the internals.

    IPS      score / max(p, TAU) ** beta                 (beta = 0 -> off)
    novelty  (1 - gamma) * rel + gamma * novelty         novelty = -log2(exposure share), 0-1
    MMR      argmax  lam * rel - (1 - lam) * max_sim(selected)   (lam = 1 -> off)
    cap      at most `cap` ads per advertiser in the top k (cap = 0 -> off)

Item similarity is content-only (works for cold ads):
    0.6 * same category + 0.3 * same known brand + 0.1 * same price tier
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bias_audit import TAU
from .contract import RankedAd, RerankResponse

SIM_W = {"cate_id": 0.6, "brand": 0.3, "price_tier": 0.1}


@dataclass(frozen=True)
class Policy:
    name: str = "baseline"
    beta: float = 0.0      # IPS strength
    gamma: float = 0.0     # novelty weight
    lam: float = 1.0       # MMR relevance weight (1 = no diversification)
    cap: int = 0           # max ads per advertiser in top k (0 = no cap)


def _minmax(x):
    x = np.asarray(x, float)
    span = x.max() - x.min() if len(x) else 0
    return np.zeros_like(x) if span == 0 else (x - x.min()) / span


def price_tier(price):
    return np.digitize(np.asarray(price, float), [0.25, 0.5, 0.75])


def similarity_matrix(c: pd.DataFrame) -> np.ndarray:
    cate = c.cate_id.to_numpy()
    brand = c.brand.to_numpy()
    tier = price_tier(c.price)
    s = SIM_W["cate_id"] * (cate[:, None] == cate[None, :])
    s = s + SIM_W["brand"] * ((brand[:, None] == brand[None, :]) & (brand[:, None] != 0))
    s = s + SIM_W["price_tier"] * (tier[:, None] == tier[None, :])
    np.fill_diagonal(s, 1.0)
    return s


def novelty(train_impressions, total_impressions, n_ads):
    """-log2 of the (add-one smoothed) exposure share, scaled to 0-1."""
    share = (np.asarray(train_impressions, float) + 1) / (total_impressions + n_ads)
    nov = -np.log2(share)
    return nov / -np.log2(1 / (total_impressions + n_ads))


def ips(c, beta, tau=TAU):
    p = np.maximum(c.propensity.to_numpy(float), tau)
    return c.score.to_numpy(float) / p ** beta


def mmr(rel, sim, k, lam):
    """Greedy Maximal Marginal Relevance. Returns selected positions."""
    n = len(rel)
    if lam >= 1.0:
        return list(np.argsort(-rel, kind="stable")[:k])
    chosen, left = [], list(range(n))
    while left and len(chosen) < k:
        if chosen:
            red = sim[np.ix_(left, chosen)].max(axis=1)
        else:
            red = np.zeros(len(left))
        val = lam * rel[left] - (1 - lam) * red
        j = left[int(np.argmax(val))]
        chosen.append(j)
        left.remove(j)
    return chosen


def apply_cap(order, customers, cap, k):
    """Keep order, skipping an ad once its advertiser has `cap` ads in the list."""
    if cap <= 0:
        return list(order[:k])
    seen, out, spill = {}, [], []
    for j in order:
        a = customers[j]
        if seen.get(a, 0) < cap:
            out.append(j)
            seen[a] = seen.get(a, 0) + 1
        else:
            spill.append(j)
        if len(out) == k:
            break
    return out


def rerank_frame(c: pd.DataFrame, policy: Policy, k: int, total_impressions: float,
                 n_ads: int) -> pd.DataFrame:
    """Return the top-k rows of c in policy order, with rel/final columns."""
    c = c.reset_index(drop=True)
    if c.empty:
        return c.assign(rel=[], novelty=[], final=[])
    rel = _minmax(ips(c, policy.beta))
    nov = novelty(c.train_impressions, total_impressions, n_ads)
    rel = (1 - policy.gamma) * rel + policy.gamma * nov
    pool = len(c)
    order = mmr(rel, similarity_matrix(c), pool, policy.lam)
    order = apply_cap(order, c.customer.to_numpy(), policy.cap, k)
    out = c.iloc[order].copy()
    out["rel"] = rel[order]
    out["novelty"] = nov[order]
    out["final"] = np.linspace(1.0, 0.0, len(order) + 1)[:-1] if policy.lam < 1 else rel[order]
    return out.reset_index(drop=True)


def rerank_pipeline(userid, c, policy, k, total_impressions, n_ads) -> RerankResponse:
    top = rerank_frame(c, policy, k, total_impressions, n_ads)
    items = tuple(RankedAd(adgroup_id=int(r.adgroup_id), rank=i + 1, base_score=float(r.score),
                           propensity=float(max(r.propensity, TAU)), final_score=float(r.final))
                  for i, r in enumerate(top.itertuples()))
    return RerankResponse(userid=int(userid), items=items, reranker=policy.name)
