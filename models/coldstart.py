"""Cold-start ranking model and subset evaluation for unseen ads and unseen users."""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from data_pipeline import config as dp_config
from models import common

LOGGER = logging.getLogger("models.coldstart")

COLDSTART_FEATURES: tuple[str, ...] = (
    "userid",
    "adgroup_id",
    "cate_id",
    "brand",
    "campaign_id",
    "price",
    "age_level",
    "final_gender_code",
    "cms_segid",
)


@dataclass
class ColdStartModel:
    """Metadata- and segment-backed cold-start ranker fitted on train only."""

    global_ctr: float
    seen_users: set[int]
    seen_ads: set[int]
    # Known-ad smoothed popularity and user residual
    ad_ctr: dict[int, float]
    user_ctr: dict[int, float]
    # Segment-level and segment+ad smoothed popularity for new users
    age_gender_ctr: dict[tuple[int, int], float]
    cms_seg_ctr: dict[int, float]
    age_gender_ad_ctr: dict[tuple[int, int, int], float]
    age_gender_cate_ctr: dict[tuple[int, int, int], float]
    price_tier_ctr: dict[int, float]
    # Known-ad content index for content similarity scoring of new ads
    price_edges: np.ndarray
    known_ad_ctrs: np.ndarray
    known_ad_tiers: np.ndarray
    known_content_mat: sp.csr_matrix  # (n_known_ads, vocab_dim) over cate/brand/campaign
    cate_vocab: dict[int, int]
    brand_vocab: dict[int, int]
    camp_vocab: dict[int, int]
    top_k_sim: int = 20

    def _score_new_ads_content(self, new_ads_df: pd.DataFrame) -> dict[int, float]:
        """Score unseen adgroup_id values by metadata cosine similarity to known ads."""
        if len(new_ads_df) == 0:
            return {}
        unique_new = new_ads_df.drop_duplicates("adgroup_id").reset_index(drop=True)
        n_new = len(unique_new)
        n_cate = len(self.cate_vocab)
        n_brand = len(self.brand_vocab)
        n_camp = len(self.camp_vocab)
        total_dim = n_cate + n_brand + n_camp

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        cates = unique_new["cate_id"].to_numpy()
        brands = unique_new["brand"].to_numpy()
        camps = unique_new["campaign_id"].to_numpy()
        new_tiers = common.price_tier_indices(unique_new["price"], self.price_edges)

        for r_idx, (c, b, k) in enumerate(zip(cates, brands, camps)):
            ci = self.cate_vocab.get(int(c))
            if ci is not None:
                rows.append(r_idx)
                cols.append(ci)
                vals.append(1.0)
            if int(b) != 0:
                bi = self.brand_vocab.get(int(b))
                if bi is not None:
                    rows.append(r_idx)
                    cols.append(n_cate + bi)
                    vals.append(0.7)
            ki = self.camp_vocab.get(int(k))
            if ki is not None:
                rows.append(r_idx)
                cols.append(n_cate + n_brand + ki)
                vals.append(0.5)

        q_mat = sp.csr_matrix((vals, (rows, cols)), shape=(n_new, total_dim), dtype=np.float32)
        sim_mat = q_mat @ self.known_content_mat.T  # sparse (n_new, n_known)

        out: dict[int, float] = {}
        new_ad_ids = unique_new["adgroup_id"].to_numpy()
        for r_idx in range(n_new):
            ad_id = int(new_ad_ids[r_idx])
            tier = int(new_tiers[r_idx])
            start, end = sim_mat.indptr[r_idx], sim_mat.indptr[r_idx + 1]
            if start == end:
                out[ad_id] = self.price_tier_ctr.get(tier, self.global_ctr)
                continue

            cand_idx = sim_mat.indices[start:end]
            cand_sim = sim_mat.data[start:end].astype(np.float64)
            # Add price-tier similarity bonus among metadata-matched known ads
            tier_match = (self.known_ad_tiers[cand_idx] == tier).astype(np.float64)
            cand_sim = cand_sim + 0.25 * tier_match

            if len(cand_sim) > self.top_k_sim:
                top_pos = np.argpartition(cand_sim, -self.top_k_sim)[-self.top_k_sim :]
                cand_idx = cand_idx[top_pos]
                cand_sim = cand_sim[top_pos]

            w_sum = float(cand_sim.sum())
            if w_sum > 0.0:
                out[ad_id] = float(np.dot(cand_sim, self.known_ad_ctrs[cand_idx]) / w_sum)
            else:
                out[ad_id] = self.price_tier_ctr.get(tier, self.global_ctr)
        return out

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict click likelihood with explicit warm, new-ad, and new-user paths."""
        common.assert_no_target_leakage(COLDSTART_FEATURES)
        n = len(df)
        scores = np.full(n, self.global_ctr, dtype=np.float64)

        uids = df["userid"].to_numpy()
        ads = df["adgroup_id"].to_numpy()
        cates = df["cate_id"].to_numpy()
        ages = df["age_level"].to_numpy()
        genders = df["final_gender_code"].to_numpy()
        segs = df["cms_segid"].to_numpy()

        is_known_user = np.fromiter((int(u) in self.seen_users for u in uids), dtype=bool, count=n)
        is_known_ad = np.fromiter((int(a) in self.seen_ads for a in ads), dtype=bool, count=n)

        new_ad_mask = ~is_known_ad
        new_ad_scores = self._score_new_ads_content(df.loc[new_ad_mask]) if new_ad_mask.any() else {}

        for idx in range(n):
            u = int(uids[idx])
            a = int(ads[idx])
            c = int(cates[idx])
            ag = (int(ages[idx]), int(genders[idx]))
            seg = int(segs[idx])

            if is_known_user[idx] and is_known_ad[idx]:
                # Warm path: smoothed ad popularity + user click-propensity residual
                base_ad = self.ad_ctr.get(a, self.global_ctr)
                u_bias = self.user_ctr.get(u, self.global_ctr) - self.global_ctr
                scores[idx] = float(np.clip(base_ad + 0.35 * u_bias, 1e-6, 1.0 - 1e-6))
            elif (not is_known_user[idx]) and is_known_ad[idx]:
                # New-user + known-ad: segment-within-ad popularity -> segment prior -> global
                seg_ad = self.age_gender_ad_ctr.get((ag[0], ag[1], a))
                if seg_ad is not None:
                    scores[idx] = seg_ad
                else:
                    ad_base = self.ad_ctr.get(a, self.global_ctr)
                    seg_prior = self.age_gender_ctr.get(ag, self.cms_seg_ctr.get(seg, self.global_ctr))
                    scores[idx] = float(np.clip(0.7 * ad_base + 0.3 * seg_prior, 1e-6, 1.0 - 1e-6))
            elif is_known_user[idx] and (not is_known_ad[idx]):
                # Known-user + new-ad: content similarity to known ads + user residual
                content_score = new_ad_scores.get(a, self.global_ctr)
                u_bias = self.user_ctr.get(u, self.global_ctr) - self.global_ctr
                scores[idx] = float(np.clip(content_score + 0.35 * u_bias, 1e-6, 1.0 - 1e-6))
            else:
                # Both unseen: content similarity for ad blended with user segment & category prior
                content_score = new_ad_scores.get(a, self.global_ctr)
                seg_cate = self.age_gender_cate_ctr.get((ag[0], ag[1], c))
                seg_prior = (
                    seg_cate
                    if seg_cate is not None
                    else self.age_gender_ctr.get(ag, self.cms_seg_ctr.get(seg, self.global_ctr))
                )
                scores[idx] = float(np.clip(0.65 * content_score + 0.35 * seg_prior, 1e-6, 1.0 - 1e-6))
        return scores

    def score_single_unseen(
        self,
        cate_id: int,
        brand: int,
        campaign_id: int,
        price: float,
        age_level: int,
        final_gender_code: int,
        cms_segid: int,
    ) -> float:
        """Convenience helper returning a finite score for a single unseen user/ad row."""
        row = pd.DataFrame(
            {
                "userid": [-1],
                "adgroup_id": [-1],
                "cate_id": [cate_id],
                "brand": [brand],
                "campaign_id": [campaign_id],
                "price": [price],
                "age_level": [age_level],
                "final_gender_code": [final_gender_code],
                "cms_segid": [cms_segid],
            }
        )
        return float(self.predict(row)[0])


def _smoothed_ctr(df: pd.DataFrame, group_cols: str | list[str], prior: float, alpha: float) -> dict[Any, float]:
    """Compute Empirical-Bayes smoothed CTR mapping keyed by group_cols."""
    grp = df.groupby(group_cols)["clk"].agg(clicks="sum", count="count")
    vals = (grp["clicks"] + alpha * prior) / (grp["count"] + alpha)
    if isinstance(group_cols, str):
        return {int(k): float(v) for k, v in vals.items()}
    return {tuple(int(x) for x in k): float(v) for k, v in vals.items()}


def fit_coldstart(
    train_df: pd.DataFrame,
    alpha_ad: float = 10.0,
    alpha_user: float = 10.0,
    alpha_seg: float = 20.0,
    top_k_sim: int = 20,
) -> ColdStartModel:
    """Fit cold-start popularity tables and known-ad content matrix on train_df only."""
    common.assert_no_target_leakage(COLDSTART_FEATURES)
    global_ctr = float(train_df["clk"].mean())

    seen_users = set(int(u) for u in train_df["userid"].unique())
    seen_ads = set(int(a) for a in train_df["adgroup_id"].unique())

    ad_ctr = _smoothed_ctr(train_df, "adgroup_id", global_ctr, alpha_ad)
    user_ctr = _smoothed_ctr(train_df, "userid", global_ctr, alpha_user)
    age_gender_ctr = _smoothed_ctr(train_df, ["age_level", "final_gender_code"], global_ctr, alpha_seg)
    cms_seg_ctr = _smoothed_ctr(train_df, "cms_segid", global_ctr, alpha_seg)
    age_gender_ad_ctr = _smoothed_ctr(
        train_df, ["age_level", "final_gender_code", "adgroup_id"], global_ctr, alpha_seg
    )
    age_gender_cate_ctr = _smoothed_ctr(
        train_df, ["age_level", "final_gender_code", "cate_id"], global_ctr, alpha_seg
    )

    edges = common.fit_price_edges(train_df)
    tiers_all = common.price_tier_indices(train_df["price"], edges)
    tier_df = pd.DataFrame({"tier": tiers_all, "clk": train_df["clk"].to_numpy()})
    price_tier_ctr = _smoothed_ctr(tier_df, "tier", global_ctr, alpha_seg)

    unique_ads = train_df.drop_duplicates("adgroup_id").reset_index(drop=True)
    known_tiers = common.price_tier_indices(unique_ads["price"], edges).astype(np.int64)
    known_ctrs = np.array([ad_ctr[int(a)] for a in unique_ads["adgroup_id"]], dtype=np.float64)

    cate_vocab = {int(v): i for i, v in enumerate(unique_ads["cate_id"].unique())}
    brand_vals = [int(v) for v in unique_ads["brand"].unique() if int(v) != 0]
    brand_vocab = {v: i for i, v in enumerate(brand_vals)}
    camp_vocab = {int(v): i for i, v in enumerate(unique_ads["campaign_id"].unique())}

    n_known = len(unique_ads)
    n_cate = len(cate_vocab)
    n_brand = len(brand_vocab)
    total_dim = n_cate + n_brand + len(camp_vocab)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for r_idx, (c, b, k) in enumerate(
        zip(
            unique_ads["cate_id"].to_numpy(),
            unique_ads["brand"].to_numpy(),
            unique_ads["campaign_id"].to_numpy(),
        )
    ):
        rows.append(r_idx)
        cols.append(cate_vocab[int(c)])
        vals.append(1.0)
        if int(b) != 0:
            rows.append(r_idx)
            cols.append(n_cate + brand_vocab[int(b)])
            vals.append(0.7)
        rows.append(r_idx)
        cols.append(n_cate + n_brand + camp_vocab[int(k)])
        vals.append(0.5)

    known_mat = sp.csr_matrix((vals, (rows, cols)), shape=(n_known, total_dim), dtype=np.float32)

    LOGGER.info(
        "Fitted ColdStartModel: %d known users, %d known ads, vocab_dim=%d",
        len(seen_users),
        len(seen_ads),
        total_dim,
    )
    return ColdStartModel(
        global_ctr=global_ctr,
        seen_users=seen_users,
        seen_ads=seen_ads,
        ad_ctr=ad_ctr,
        user_ctr=user_ctr,
        age_gender_ctr=age_gender_ctr,
        cms_seg_ctr=cms_seg_ctr,
        age_gender_ad_ctr=age_gender_ad_ctr,
        age_gender_cate_ctr=age_gender_cate_ctr,
        price_tier_ctr=price_tier_ctr,
        price_edges=edges,
        known_ad_ctrs=known_ctrs,
        known_ad_tiers=known_tiers,
        known_content_mat=known_mat,
        cate_vocab=cate_vocab,
        brand_vocab=brand_vocab,
        camp_vocab=camp_vocab,
        top_k_sim=top_k_sim,
    )


def evaluate_coldstart_subsets(
    model: ColdStartModel,
    test_df: pd.DataFrame,
    scores: np.ndarray,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Compute metrics on all test rows, new-ad rows, new-user rows, and warm rows."""
    is_new_ad = ~test_df["adgroup_id"].isin(model.seen_ads)
    is_new_user = ~test_df["userid"].isin(model.seen_users)
    is_warm = (~is_new_ad) & (~is_new_user)

    subsets = {
        "all_test": np.ones(len(test_df), dtype=bool),
        "new_ad_rows": is_new_ad.to_numpy(),
        "new_user_rows": is_new_user.to_numpy(),
        "both_cold_rows": (is_new_ad & is_new_user).to_numpy(),
        "warm_rows": is_warm.to_numpy(),
    }

    report: dict[str, dict[str, Any]] = {}
    for name, mask in subsets.items():
        n_rows = int(mask.sum())
        if n_rows == 0:
            report[name] = {"rows": 0}
            continue
        sub_df = test_df.loc[mask]
        sub_scores = scores[mask]
        if sub_df["clk"].nunique() < 2:
            report[name] = {"rows": n_rows}
            continue
        metrics = common.evaluate_predictions(sub_df, sub_scores, seed=seed)
        report[name] = {"rows": n_rows, **metrics}
    return report


def run_coldstart(
    seed: int = dp_config.SEED,
    save_ckpt: bool = True,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Fit ColdStartModel on train, score test, save predictions/ckpt, and report subsets."""
    common.setup_logging()
    common.set_seed(seed)
    cols = [
        "row_id",
        "clk",
        *COLDSTART_FEATURES,
    ]
    train_df, _, test_df = common.load_splits(columns=cols)
    model = fit_coldstart(train_df)
    scores = model.predict(test_df)

    common.save_predictions(
        pd.DataFrame({"row_id": test_df["row_id"], "score": scores}),
        variant="coldstart",
        seed=seed,
    )
    if save_ckpt:
        common.save_checkpoint(model, f"coldstart_seed{seed}.pkl")

    full_metrics = common.evaluate_predictions(test_df, scores, seed=seed)
    subset_metrics = evaluate_coldstart_subsets(model, test_df, scores, seed=seed)
    for subset_name, m in subset_metrics.items():
        LOGGER.info(
            "ColdStart subset %-14s | rows=%6d | AUC=%s | NDCG@10=%s",
            subset_name,
            m["rows"],
            f"{m['AUC']:.4f}" if "AUC" in m else "n/a",
            f"{m['NDCG@10']:.4f}" if "NDCG@10" in m and np.isfinite(m["NDCG@10"]) else "n/a",
        )
    return full_metrics, subset_metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Run cold-start ranking model and subset analysis.")
    ap.add_argument("--seed", type=int, default=dp_config.SEED)
    args = ap.parse_args()
    full_metrics, subset_metrics = run_coldstart(seed=args.seed)
    print("coldstart", {k: round(v, 4) if np.isfinite(v) else v for k, v in full_metrics.items()})
    for name, m in subset_metrics.items():
        fmt = {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in m.items()}
        print(f"  [{name}]", fmt)


if __name__ == "__main__":
    main()
