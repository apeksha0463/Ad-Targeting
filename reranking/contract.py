"""FROZEN reranker <-> app contract, version 1.0.0.

The app (app/streamlit_app.py) and every reranker talk only through these
types. Changing a field is a breaking change: bump CONTRACT_VERSION, update
reranking/contract_v1.json and tell the other module owners.
tests/test_reranking.py fails if the dataclasses and the JSON schema drift.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

CONTRACT_VERSION = "1.0.0"
SCHEMA_PATH = Path(__file__).with_name("contract_v1.json")


@dataclass(frozen=True)
class Candidate:
    """One ad proposed by a ranking model for a user."""
    adgroup_id: int
    score: float                 # model score, higher = better
    cate_id: int = 0
    customer: int = 0            # advertiser
    brand: int = 0               # 0 = unknown
    price: float = 0.0


@dataclass(frozen=True)
class RerankRequest:
    userid: int
    candidates: tuple[Candidate, ...]
    k: int = 10
    pid: int | None = None       # ad slot / scenario, if known


@dataclass(frozen=True)
class RankedAd:
    adgroup_id: int
    rank: int                    # 1-based
    base_score: float            # Candidate.score
    propensity: float            # from propensities.json, >= TAU
    final_score: float           # score used for the final order


@dataclass(frozen=True)
class RerankResponse:
    userid: int
    items: tuple[RankedAd, ...]
    reranker: str
    contract_version: str = field(default=CONTRACT_VERSION)

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def load_schema():
    return json.loads(SCHEMA_PATH.read_text())
