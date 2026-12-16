"""Collaborative filtering models using Cornac (ItemKNN, UserKNN, SVD)."""
#users who clicked similar ads will like similar ads
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Any, Sequence

import cornac
import numpy as np
import pandas as pd
from cornac.exception import ScoreException
from cornac.models import BPR, ItemKNN, SVD, UserKNN

from data_pipeline import config as dp_config
from models import common

LOGGER = logging.getLogger("models.cf")

CF_FEATURES: tuple[str, ...] = ("userid", "adgroup_id")


@dataclass
class CornacCFModel:
    """Wrapper around a fitted Cornac CF recommender with sparsity filtering and fallback."""

    variant: str
    model: Any
    uid_map: dict[int, int]
    iid_map: dict[int, int]
    default_score: float
    min_user_impr: int
    min_item_impr: int
    max_user_impr: int | None
    n_train_users: int
    n_train_items: int
    n_train_interactions: int

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Score (userid, adgroup_id) pairs; fall back to default_score for unseen IDs."""
        common.assert_no_target_leakage(CF_FEATURES)
        n = len(df)
        scores = np.full(n, self.default_score, dtype=np.float64)
        uids = df["userid"].map(self.uid_map).to_numpy()
        iids = df["adgroup_id"].map(self.iid_map).to_numpy()
        both_known = (~np.isnan(uids)) & (~np.isnan(iids))

        if isinstance(self.model, BPR):
            ui = uids[both_known].astype(np.int64)
            ii = iids[both_known].astype(np.int64)
            preds = (np.sum(self.model.u_factors[ui] * self.model.i_factors[ii], axis=1)
                     + self.model.i_biases[ii])
            scores[both_known] = np.where(np.isfinite(preds), preds, self.default_score)
            return scores

        if isinstance(self.model, SVD):
            ui = uids[both_known].astype(np.int64)
            ii = iids[both_known].astype(np.int64)
            dot = np.sum(self.model.u_factors[ui] * self.model.i_factors[ii], axis=1)
            preds = self.model.global_mean + self.model.i_biases[ii] + self.model.u_biases[ui] + dot
            preds = np.where(np.isfinite(preds), preds, self.default_score)
            scores[both_known] = preds
            return scores

        # ItemKNN / UserKNN score per known pair (with ScoreException guard)
        known_indices = np.flatnonzero(both_known)
        u_arr = uids[known_indices].astype(np.int64)
        i_arr = iids[known_indices].astype(np.int64)
        score_fn = self.model.score
        for pos, ui, ii in zip(known_indices, u_arr, i_arr):
            try:
                val = float(score_fn(int(ui), int(ii)))
                if np.isfinite(val):
                    scores[pos] = val
            except ScoreException:
                pass
        return scores


def prepare_interaction_dataset(
    train_df: pd.DataFrame,
    min_user_impr: int,
    min_item_impr: int,
    max_user_impr: int | None = 500,
    seed: int = dp_config.SEED,
) -> tuple[cornac.data.Dataset, float, int]:
    """Filter sparse users/ads, cap heavy users, aggregate (user, ad) CTR, build Cornac Dataset."""
    common.assert_no_target_leakage(CF_FEATURES)
    global_ctr = float(train_df["clk"].mean())

    uc = train_df["userid"].value_counts()
    ic = train_df["adgroup_id"].value_counts()
    keep_users = uc[uc >= min_user_impr].index
    keep_items = ic[ic >= min_item_impr].index

    sub = train_df[
        train_df["userid"].isin(keep_users) & train_df["adgroup_id"].isin(keep_items)
    ][["userid", "adgroup_id", "clk"]]

    if max_user_impr is not None and max_user_impr > 0:
        # Cap ultra-active users deterministically without touching labels to sort
        sub = sub.sample(frac=1.0, random_state=seed) if len(sub) > 0 else sub
        sub = sub.groupby("userid", sort=False).head(max_user_impr)

    agg = sub.groupby(["userid", "adgroup_id"], as_index=False)["clk"].mean()
    uir = list(zip(agg["userid"].to_numpy(), agg["adgroup_id"].to_numpy(), agg["clk"].to_numpy()))
    dataset = cornac.data.Dataset.from_uir(uir, seed=seed)
    LOGGER.info(
        "Prepared Cornac UIR dataset (min_u=%d, min_i=%d, max_u=%s): %d users, %d items, %d pairs",
        min_user_impr,
        min_item_impr,
        max_user_impr,
        dataset.num_users,
        dataset.num_items,
        len(agg),
    )
    return dataset, global_ctr, len(agg)


def fit_itemknn(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None = None,
    seed: int = dp_config.SEED,
    min_user_impr: int = 10,
    min_item_impr: int = 10,
    max_user_impr: int | None = 500,
    k_candidates: Sequence[int] = (20, 40),
) -> CornacCFModel:
    """Fit Cornac ItemKNN on filtered train user-ad matrix; tune k on valid AUC."""
    ds, global_ctr, nnz = prepare_interaction_dataset(
        train_df,
        min_user_impr=min_user_impr,
        min_item_impr=min_item_impr,
        max_user_impr=max_user_impr,
        seed=seed,
    )

    def _fit_one(k: int) -> CornacCFModel:
        model = ItemKNN(
            k=k,
            similarity="cosine",
            mean_centered=True,
            num_threads=4,
            seed=seed,
            verbose=False,
        )
        model.fit(ds)
        return CornacCFModel(
            variant="itemknn",
            model=model,
            uid_map=dict(ds.uid_map),
            iid_map=dict(ds.iid_map),
            default_score=global_ctr,
            min_user_impr=min_user_impr,
            min_item_impr=min_item_impr,
            max_user_impr=max_user_impr,
            n_train_users=ds.num_users,
            n_train_items=ds.num_items,
            n_train_interactions=nnz,
        )

    if valid_df is None or len(k_candidates) == 1:
        return _fit_one(k_candidates[0])

    best_wrapper = None
    best_auc = -1.0
    for k in k_candidates:
        wrapper = _fit_one(k)
        metrics = common.evaluate_predictions(valid_df, wrapper.predict(valid_df), seed=seed)
        LOGGER.info("ItemKNN k=%d | valid AUC=%.4f NDCG@10=%.4f", k, metrics["AUC"], metrics["NDCG@10"])
        if metrics["AUC"] > best_auc:
            best_auc = metrics["AUC"]
            best_wrapper = wrapper
    assert best_wrapper is not None
    return best_wrapper


def fit_userknn(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None = None,
    seed: int = dp_config.SEED,
    min_user_impr: int = 10,
    min_item_impr: int = 10,
    max_user_impr: int | None = 500,
    k_candidates: Sequence[int] = (20, 40),
) -> CornacCFModel:
    """Fit Cornac UserKNN on filtered train user-ad matrix; tune k on valid AUC."""
    ds, global_ctr, nnz = prepare_interaction_dataset(
        train_df,
        min_user_impr=min_user_impr,
        min_item_impr=min_item_impr,
        max_user_impr=max_user_impr,
        seed=seed,
    )

    def _fit_one(k: int) -> CornacCFModel:
        model = UserKNN(
            k=k,
            similarity="cosine",
            mean_centered=True,
            num_threads=4,
            seed=seed,
            verbose=False,
        )
        model.fit(ds)
        return CornacCFModel(
            variant="userknn",
            model=model,
            uid_map=dict(ds.uid_map),
            iid_map=dict(ds.iid_map),
            default_score=global_ctr,
            min_user_impr=min_user_impr,
            min_item_impr=min_item_impr,
            max_user_impr=max_user_impr,
            n_train_users=ds.num_users,
            n_train_items=ds.num_items,
            n_train_interactions=nnz,
        )

    if valid_df is None or len(k_candidates) == 1:
        return _fit_one(k_candidates[0])

    best_wrapper = None
    best_auc = -1.0
    for k in k_candidates:
        wrapper = _fit_one(k)
        metrics = common.evaluate_predictions(valid_df, wrapper.predict(valid_df), seed=seed)
        LOGGER.info("UserKNN k=%d | valid AUC=%.4f NDCG@10=%.4f", k, metrics["AUC"], metrics["NDCG@10"])
        if metrics["AUC"] > best_auc:
            best_auc = metrics["AUC"]
            best_wrapper = wrapper
    assert best_wrapper is not None
    return best_wrapper


def fit_svd(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None = None,
    seed: int = dp_config.SEED,
    min_user_impr: int = 2,
    min_item_impr: int = 2,
    max_user_impr: int | None = 500,
    k_candidates: Sequence[int] = (16, 32),
    reg_candidates: Sequence[float] = (0.02, 0.05),
) -> CornacCFModel:
    """Fit Cornac SVD on filtered train user-ad matrix; tune (k, lambda_reg) on valid AUC."""
    ds, global_ctr, nnz = prepare_interaction_dataset(
        train_df,
        min_user_impr=min_user_impr,
        min_item_impr=min_item_impr,
        max_user_impr=max_user_impr,
        seed=seed,
    )

    def _fit_one(k: int, reg: float) -> CornacCFModel:
        model = SVD(
            k=k,
            max_iter=20,
            learning_rate=0.01,
            lambda_reg=reg,
            early_stop=False,
            num_threads=0,
            seed=seed,
            verbose=False,
        )
        model.fit(ds)
        return CornacCFModel(
            variant="svd",
            model=model,
            uid_map=dict(ds.uid_map),
            iid_map=dict(ds.iid_map),
            default_score=global_ctr,
            min_user_impr=min_user_impr,
            min_item_impr=min_item_impr,
            max_user_impr=max_user_impr,
            n_train_users=ds.num_users,
            n_train_items=ds.num_items,
            n_train_interactions=nnz,
        )

    configs = [(k, reg) for k in k_candidates for reg in reg_candidates]
    if valid_df is None or len(configs) == 1:
        k, reg = configs[0]
        return _fit_one(k, reg)

    best_wrapper = None
    best_auc = -1.0
    for k, reg in configs:
        wrapper = _fit_one(k, reg)
        metrics = common.evaluate_predictions(valid_df, wrapper.predict(valid_df), seed=seed)
        LOGGER.info(
            "SVD k=%d reg=%.3f | valid AUC=%.4f NDCG@10=%.4f",
            k,
            reg,
            metrics["AUC"],
            metrics["NDCG@10"],
        )
        if metrics["AUC"] > best_auc:
            best_auc = metrics["AUC"]
            best_wrapper = wrapper
    assert best_wrapper is not None
    return best_wrapper


def fit_bpr(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None = None,
    seed: int = dp_config.SEED,
    k_candidates: Sequence[int] = (32, 64),
    reg_candidates: Sequence[float] = (0.001, 0.01),
    max_iter: int = 200,
) -> CornacCFModel:
    """Cornac BPR (implicit pairwise ranking, Day 6): positives = clicked (user, ad) pairs.

    Day 6 guidance: for click logs, BPR/WMF optimize Top-K ranking directly, unlike
    rating-reconstruction SVD. Tuned on validation NDCG@10 (never on test).
    Users/ads without a training click fall back to a score below every known pair.
    """
    common.assert_no_target_leakage(CF_FEATURES)
    pos = train_df.loc[train_df["clk"] == 1, ["userid", "adgroup_id"]].drop_duplicates()
    uir = list(zip(pos["userid"].to_numpy(), pos["adgroup_id"].to_numpy(), np.ones(len(pos))))
    ds = cornac.data.Dataset.from_uir(uir, seed=seed)
    LOGGER.info("BPR on %d clicked pairs: %d users, %d ads", len(pos), ds.num_users, ds.num_items)

    def _fit_one(k: int, reg: float) -> CornacCFModel:
        model = BPR(k=k, max_iter=max_iter, learning_rate=0.01, lambda_reg=reg,
                    seed=seed, verbose=False)
        model.fit(ds)
        return CornacCFModel(
            variant="bpr", model=model, uid_map=dict(ds.uid_map), iid_map=dict(ds.iid_map),
            default_score=-1e3, min_user_impr=1, min_item_impr=1, max_user_impr=None,
            n_train_users=ds.num_users, n_train_items=ds.num_items, n_train_interactions=len(pos))

    configs = [(k, reg) for k in k_candidates for reg in reg_candidates]
    if valid_df is None or len(configs) == 1:
        return _fit_one(*configs[0])
    best, best_ndcg = None, -1.0
    for k, reg in configs:
        w = _fit_one(k, reg)
        m = common.evaluate_predictions(valid_df, w.predict(valid_df), seed=seed)
        LOGGER.info("BPR k=%d reg=%.3f | valid NDCG@10=%.4f AUC=%.4f", k, reg, m["NDCG@10"], m["AUC"])
        if m["NDCG@10"] > best_ndcg:
            best, best_ndcg = w, m["NDCG@10"]
    return best


def run_cf(seed: int = dp_config.SEED, save_ckpt: bool = True) -> dict[str, dict[str, float]]:
    """Train, tune on valid, evaluate on test, and save predictions for ItemKNN, UserKNN, SVD."""
    common.setup_logging()
    common.set_seed(seed)
    train_df, valid_df, test_df = common.load_splits(columns=["row_id", "userid", "adgroup_id", "clk"])

    results: dict[str, dict[str, float]] = {}
    for name, fn in [
        ("itemknn", fit_itemknn),
        ("userknn", fit_userknn),
        ("svd", fit_svd),
    ]:
        wrapper = fn(train_df, valid_df=valid_df, seed=seed)
        scores = wrapper.predict(test_df)
        common.save_predictions(
            pd.DataFrame({"row_id": test_df["row_id"], "score": scores}),
            variant=name,
            seed=seed,
        )
        if save_ckpt:
            common.save_checkpoint(wrapper, f"{name}_seed{seed}.pkl")
        results[name] = common.evaluate_predictions(test_df, scores, seed=seed)

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Cornac collaborative filtering models.")
    ap.add_argument("--seed", type=int, default=dp_config.SEED)
    args = ap.parse_args()
    res = run_cf(seed=args.seed)
    for name, metrics in res.items():
        print(name, {k: round(v, 4) if np.isfinite(v) else v for k, v in metrics.items()})


if __name__ == "__main__":
    main()
