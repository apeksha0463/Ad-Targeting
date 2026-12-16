"""Stage 3 evaluation on the full test set: reranking policies on top of the Stage-2 ranker.

    python -m reranking.stage3_eval

For every test user with a click: Stage-1 pool (data/stage1/test_candidates.parquet)
-> Stage-2 serving ranker (LightGBM `ltr_nomodel`) -> each Stage-3 policy -> top 10.
Reports end-to-end accuracy (NDCG@10, MAP@10, HitRate@10, MRR), marketplace health
(Coverage@10, Gini@10 of exposure, share of slots for rarely shown / new ads),
list diversity (ILD, advertisers per list) and Stage-3 latency per user (p50 / p95).

Writes reports/stage3_results.json and reports/stage3_results.md.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import coverage_gini, evaluate_lists
from models import ltr, stage2

from .bandit import ThompsonSlot, explorable
from .bias_audit import TAU
from .policies import Policy, rerank_frame, similarity_matrix

POLICIES = [
    Policy("stage2_only"),
    Policy("ips_b0.25", beta=0.25),
    Policy("mmr_l0.7", lam=0.7),
    Policy("cap2", cap=2),
    Policy("balanced", beta=0.25, gamma=0.1, lam=0.7, cap=2),
]
EXPLORE = ["stage2_only", "balanced"]          # also evaluated with the Thompson slot


def scored_pools(data_dir="data/day11", serving="ltr_nomodel"):
    d = Path(data_dir)
    test = pd.read_parquet(d / "test.parquet")
    train = pd.read_parquet(d / "train.parquet", columns=["userid", "clk"])
    ads = pd.read_parquet(d / "ads.parquet")
    pool = pd.read_parquet("data/stage1/test_candidates.parquet")
    pool["stage1_score"] = 1.0 / (60 + pool["pool_rank"])
    cand = stage2.candidate_frame(pool, test, ads)
    cand["user_in_train"] = cand.userid.isin(set(train.userid))
    booster, feats = pickle.loads(Path("data/stage2/ltr.pkl").read_bytes())[serving]
    cand["score"] = ltr.predict(booster, cand, feats, float(train.clk.mean()))
    props = json.loads(Path("reranking/propensities.json").read_text())
    cand["propensity"] = cand.adgroup_id.astype(str).map(props["propensities"]).fillna(props["default"])
    truth = (test[(test.clk == 1) & test.userid.isin(set(pool.userid))]
             .groupby("userid").adgroup_id.agg(set).to_dict())
    exp = pd.read_parquet("ui_data/ad_exposure.parquet")
    return cand, truth, exp, len(ads)


def run(k=10, seed=42):
    cand, truth, exp, n_catalog = scored_pools()
    total, n_ads = float(exp.train_impressions.sum()), int(len(exp))
    prior = ThompsonSlot.from_exposure(exp)
    props = dict(zip(cand.adgroup_id, cand.propensity))
    is_expl = explorable(props, set(exp.adgroup_id.astype(int)))
    groups = {u: g.reset_index(drop=True) for u, g in cand.groupby("userid")}
    out = {}
    for p in POLICIES:
        for explore in ([False, True] if p.name in EXPLORE else [False]):
            name = p.name + ("+explore" if explore else "")
            lists, ild, advs, tail, ms = {}, [], [], [], []
            rng_seed = seed
            for u, g in groups.items():
                t0 = time.perf_counter()
                top = rerank_frame(g, p, k, total, n_ads)
                order = top.adgroup_id.tolist()
                if explore:
                    order, _ = prior.apply(order, g.sort_values("score", ascending=False)
                                           .adgroup_id.tolist(), is_expl, seed=rng_seed)
                    rng_seed += 1
                ms.append((time.perf_counter() - t0) * 1000)
                lists[u] = order
                sel = g.set_index("adgroup_id").loc[order].reset_index()
                n = len(sel)
                if n > 1:
                    sim = similarity_matrix(sel)
                    ild.append(1 - (sim.sum() - n) / (n * (n - 1)))
                advs.append(sel.customer.nunique())
                tail.append(float(((sel.propensity <= TAU) | (sel.train_impressions.fillna(0) == 0)).mean()))
            m = {**evaluate_lists(lists, truth, k), **coverage_gini(lists, n_catalog, k)}
            m.update(ILD=float(np.mean(ild)), advertisers_per_list=float(np.mean(advs)),
                     rare_or_new_share=float(np.mean(tail)),
                     latency_ms={"p50": round(float(np.percentile(ms, 50)), 2),
                                 "p95": round(float(np.percentile(ms, 95)), 2)})
            out[name] = m
    write(out)
    return out


def write(res, out="reports"):
    Path(out).mkdir(exist_ok=True)
    Path(out, "stage3_results.json").write_text(json.dumps(res, indent=2))
    base = res["stage2_only"]["NDCG@10"]
    cols = ["NDCG@10", "MAP@10", "HitRate@10", "MRR", "Coverage@10", "Gini@10", "ILD",
            "advertisers_per_list", "rare_or_new_share"]
    lines = ["# Stage 3 reranking results (test, end-to-end)", "",
             f"{res['stage2_only']['users']:,} test users with a click. Base order = Stage-2 serving "
             "ranker (`ltr_nomodel`) on each user's Stage-1 pool; each policy reorders it; `+explore` "
             "puts one Thompson-sampling pick (new or rarely shown ad) in slot 4.", "",
             "| policy | " + " | ".join(cols) + " | ΔNDCG | p50 ms | p95 ms |",
             "|---|" + "---|" * (len(cols) + 3)]
    for n, r in res.items():
        lines.append(f"| {n} | " + " | ".join(f"{r[c]:.4f}" for c in cols)
                     + f" | {r['NDCG@10'] - base:+.4f} | {r['latency_ms']['p50']} | {r['latency_ms']['p95']} |")
    lines.append("")
    Path(out, "stage3_results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    run()
    print(Path("reports/stage3_results.md").read_text())
