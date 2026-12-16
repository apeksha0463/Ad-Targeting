"""Accuracy vs. diversity / fairness trade-off of the reranking policies.

    python -m reranking.tradeoff [--data-dir ui_data] [--k 10]

Runs every policy in POLICIES on each user's logged test candidates (the
ui_data subset by default, real TaobaoAd_x1 rows), scored by the smoothed
MostPop CTR from train, and reports per policy (averaged over users):

  accuracy   HitRate@k, Recall@k, NDCG@k of logged clicks (users with >= 1 click)
  diversity  intra-list diversity (1 - mean pairwise similarity), distinct
             categories and advertisers per list, max ads from one advertiser
  exposure   novelty, share of slots given to tail ads (propensity at TAU),
             catalog coverage, Gini of exposure over the ads shown

Writes reranking/tradeoff.csv, reranking/tradeoff.md and reranking/tradeoff.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .bias_audit import TAU, gini
from .policies import Policy, rerank_frame, similarity_matrix

HERE = Path(__file__).parent

POLICIES = [
    Policy("baseline"),
    Policy("ips_b0.25", beta=0.25),
    Policy("ips_b0.5", beta=0.5),
    Policy("novelty_g0.2", gamma=0.2),
    Policy("mmr_l0.7", lam=0.7),
    Policy("mmr_l0.5", lam=0.5),
    Policy("cap2", cap=2),
    Policy("cap1", cap=1),
    Policy("combined", beta=0.25, gamma=0.1, lam=0.7, cap=2),
]


def load_candidates(data_dir, propensities_path=HERE / "propensities.json", alpha=20.0):
    d = Path(data_dir)
    rows = pd.read_parquet(d / "ui_test_subset.parquet",
                           columns=["userid", "adgroup_id", "clk", "cate_id", "brand",
                                    "customer", "price"])
    exp = pd.read_parquet(d / "ad_exposure.parquet")
    g = exp.train_clicks.sum() / exp.train_impressions.sum()
    c = (rows.groupby(["userid", "adgroup_id"], as_index=False)
         .agg(clk=("clk", "max"), cate_id=("cate_id", "first"), brand=("brand", "first"),
              customer=("customer", "first"), price=("price", "first"))
         .merge(exp, on="adgroup_id", how="left"))
    c[["train_impressions", "train_clicks"]] = c[["train_impressions", "train_clicks"]].fillna(0)
    c["score"] = (c.train_clicks + alpha * g) / (c.train_impressions + alpha)
    props = json.loads(Path(propensities_path).read_text())
    c["propensity"] = c.adgroup_id.astype(str).map(props["propensities"]).fillna(props["default"])
    return c, float(exp.train_impressions.sum()), int(len(exp))


def list_metrics(top, all_clicks, k):
    hits = top.clk.to_numpy()
    gains = hits / np.log2(np.arange(2, len(hits) + 2))
    ideal = (1 / np.log2(np.arange(2, min(all_clicks, k) + 2))).sum() if all_clicks else 0
    sim = similarity_matrix(top) if len(top) > 1 else np.ones((1, 1))
    n = len(top)
    ild = 1 - (sim.sum() - n) / (n * (n - 1)) if n > 1 else 0.0
    return {
        "hit": float(hits.any()) if all_clicks else np.nan,
        "recall": hits.sum() / min(all_clicks, k) if all_clicks else np.nan,
        "ndcg": gains.sum() / ideal if all_clicks else np.nan,
        "ild": ild,
        "categories": top.cate_id.nunique(),
        "advertisers": top.customer.nunique(),
        "max_per_adv": int(top.customer.value_counts().max()),
        "novelty": float(top.novelty.mean()),
        "tail_share": float((top.propensity <= TAU).mean()),
    }


def run(data_dir="ui_data", k=10, min_candidates=None):
    c, total, n_ads = load_candidates(data_dir)
    min_candidates = min_candidates or k + 1      # reranking only matters with > k candidates
    groups = [(u, g) for u, g in c.groupby("userid") if len(g) >= min_candidates]
    rows = []
    for p in POLICIES:
        per_user, shown = [], []
        for u, g in groups:
            top = rerank_frame(g, p, k, total, n_ads)
            per_user.append(list_metrics(top, int(g.clk.sum()), k))
            shown.append(top.adgroup_id)
        m = pd.DataFrame(per_user).mean(numeric_only=True)
        exp = pd.concat(shown).value_counts()
        rows.append({"policy": p.name, "beta": p.beta, "gamma": p.gamma, "lambda": p.lam,
                     "cap": p.cap, f"HitRate@{k}": m.hit, f"Recall@{k}": m.recall,
                     f"NDCG@{k}": m.ndcg, "ILD": m.ild, "categories": m.categories,
                     "advertisers": m.advertisers, "max_per_adv": m.max_per_adv,
                     "novelty": m.novelty, "tail_share": m.tail_share,
                     "coverage": len(exp) / c.adgroup_id.nunique(),
                     "exposure_gini": gini(exp.to_numpy())})
    t = pd.DataFrame(rows)
    info = {"users": len(groups), "users_with_click": int(sum(g.clk.sum() > 0 for _, g in groups)),
            "candidates": int(sum(len(g) for _, g in groups)), "k": k}
    return t, info


def write(t, info, out=HERE, k=10):
    out = Path(out)
    t.round(4).to_csv(out / "tradeoff.csv", index=False)
    base = t.iloc[0]
    acc = f"NDCG@{k}"
    lines = ["# Reranking trade-off analysis", "",
             f"Real TaobaoAd_x1 test rows from `ui_data/`: {info['users']} users with more than "
             f"{k} candidate ads ({info['candidates']:,} candidates, "
             f"{info['users_with_click']} users with a click). Base score = smoothed train CTR "
             "(MostPop). Generated by `python -m reranking.tradeoff`.", "",
             "| policy | HitRate | NDCG | ΔNDCG | ILD | advertisers | max/adv | novelty | tail share | coverage | exposure Gini |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples(index=False):
        d = getattr(r, f"NDCG_{k}") if hasattr(r, f"NDCG_{k}") else r[t.columns.get_loc(acc)]
        lines.append(
            f"| {r.policy} | {r[t.columns.get_loc(f'HitRate@{k}')]:.3f} | {d:.3f} | "
            f"{d - base[acc]:+.3f} | {r.ILD:.3f} | {r.advertisers:.2f} | {r.max_per_adv:.2f} | "
            f"{r.novelty:.3f} | {r.tail_share:.3f} | {r.coverage:.3f} | {r.exposure_gini:.3f} |")
    best = t.iloc[1:].assign(gain=lambda x: x.ILD - base.ILD, loss=lambda x: base[acc] - x[acc])
    lines += ["", "Reading the table: ILD = intra-list diversity (higher = more varied lists); "
              "tail share = share of slots given to ads with propensity at the TAU floor; "
              "max/adv = most ads from one advertiser in a list.", "",
              f"Largest diversity gain: **{best.loc[best.gain.idxmax(), 'policy']}** "
              f"(ILD {base.ILD:.3f} -> {best.ILD.max():.3f}). Best NDCG among "
              f"policies that raise ILD: **"
              f"{best[best.gain > 0].sort_values('loss').iloc[0].policy if (best.gain > 0).any() else 'none'}**. "
              f"Small sample ({info['users_with_click']} users with a click): treat "
              "differences under about 0.03 as noise.",
              ""]
    (out / "tradeoff.md").write_text("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(t.ILD, t[acc], color="#0d7680")
        for r in t.itertuples(index=False):
            ax.annotate(r.policy, (r.ILD, r[t.columns.get_loc(acc)]), fontsize=8,
                        xytext=(4, 3), textcoords="offset points")
        ax.set_xlabel("Intra-list diversity (higher = more varied)")
        ax.set_ylabel(acc + " of logged clicks")
        ax.set_title("Accuracy vs diversity by reranking policy")
        fig.tight_layout()
        fig.savefig(out / "tradeoff.png", dpi=150)
        plt.close(fig)
    except ImportError:  # pragma: no cover
        pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="ui_data")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args(argv)
    t, info = run(a.data_dir, a.k)
    write(t, info, a.out, a.k)
    print(json.dumps(info))
    print(t.round(4).to_string(index=False))
    return t


if __name__ == "__main__":
    main()
