"""Stage 3 exploration slot with Thompson sampling (Day 5 bandits, Day 13 "exploration slot").

Pure exploitation never shows new or rarely shown ads, so they never earn clicks
(the feedback loop from Day 5). We reserve ONE slot (default: position 4) for
exploration:

  * arms     = candidates outside the exploited top-k that are new (not in train)
               or rarely shown (propensity at the TAU floor)
  * posterior = Beta(a0 + clicks, b0 + skips) per ad, prior centred on the global CTR
  * choose   = the arm with the highest random draw from its posterior
  * learn    = clicks / skips logged by the app update the posterior (update())

Thompson sampling is the Day 5 recommendation for ad and slate ranking: robust to
delayed feedback, and it explores uncertain arms instead of uniformly random ones.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bias_audit import TAU


@dataclass
class ThompsonSlot:
    global_ctr: float = 0.05
    prior_strength: float = 20.0          # a0 + b0
    slot: int = 4                         # 1-based position reserved for exploration
    clicks: dict = field(default_factory=dict)
    skips: dict = field(default_factory=dict)

    @property
    def a0(self):
        return self.global_ctr * self.prior_strength

    @property
    def b0(self):
        return (1 - self.global_ctr) * self.prior_strength

    @classmethod
    def from_exposure(cls, exposure, **kw):
        """Seed posteriors from train exposure (adgroup_id, train_impressions, train_clicks)."""
        tot_i, tot_c = exposure.train_impressions.sum(), exposure.train_clicks.sum()
        b = cls(global_ctr=float(tot_c / tot_i) if tot_i else 0.05, **kw)
        b.clicks = dict(zip(exposure.adgroup_id.astype(int), exposure.train_clicks.astype(int)))
        b.skips = dict(zip(exposure.adgroup_id.astype(int),
                           (exposure.train_impressions - exposure.train_clicks).astype(int)))
        return b

    def sample(self, ads, rng):
        a = np.array([self.a0 + self.clicks.get(int(x), 0) for x in ads], float)
        b = np.array([self.b0 + self.skips.get(int(x), 0) for x in ads], float)
        return rng.beta(a, b)

    def update(self, adgroup_id, clicked):
        d = self.clicks if clicked else self.skips
        d[int(adgroup_id)] = d.get(int(adgroup_id), 0) + 1

    def apply(self, ranked, pool, is_explorable, seed=None):
        """Insert one exploration ad at `slot`.

        ranked: exploited order (list of adgroup_id), already the final top-k
        pool:   all candidates (list of adgroup_id) for this request
        is_explorable: adgroup_id -> bool (new ad, or propensity <= TAU)
        Returns (new list, explored adgroup_id or None). List length is unchanged.
        """
        rng = np.random.default_rng(seed)
        arms = [a for a in pool if a not in set(ranked) and is_explorable(a)]
        if not arms or len(ranked) < self.slot - 1:
            return list(ranked), None
        pick = arms[int(np.argmax(self.sample(arms, rng)))]
        out = list(ranked[: self.slot - 1]) + [pick] + list(ranked[self.slot - 1:])
        return out[: len(ranked)], pick

    def save(self, path):
        Path(path).write_text(json.dumps({"global_ctr": self.global_ctr,
                                          "prior_strength": self.prior_strength,
                                          "slot": self.slot}))


def explorable(propensities, train_ads, tau=TAU):
    """New ad (not in train) or rarely shown ad (propensity at the TAU floor)."""
    return lambda a: (int(a) not in train_ads) or propensities.get(int(a), tau) <= tau
