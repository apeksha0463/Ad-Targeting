"""Baseline ranking models: smoothed MostPop and content-based TF-IDF."""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from data_pipeline import config as dp_config
from models import common

LOGGER = logging.getLogger("models.baselines")

MOSTPOP_FEATURES: tuple[str, ...] = ("adgroup_id",)
TFIDF_FEATURES: tuple[str, ...] = (
    "cate_id",
    "brand",
    "price",
    "campaign_id",
    "cate_his",
    "brand_his",
    "btag_his",
)


@dataclass
class MostPopModel:
    """Empirical-Bayes smoothed ad click-rate popularity baseline fitted on train."""

    alpha: float
    global_ctr: float
    ad_scores: pd.Series  # index: adgroup_id, values: smoothed click probability

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict smoothed click probability for each row in df."""
        common.assert_no_target_leakage(MOSTPOP_FEATURES)
        mapped = df["adgroup_id"].map(self.ad_scores)
        return mapped.fillna(self.global_ctr).to_numpy(dtype=np.float64)


def fit_mostpop(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None = None,
    alphas: Sequence[float] = (1.0, 5.0, 10.0, 20.0, 50.0, 100.0),
) -> MostPopModel:
    """Fit smoothed MostPop on train_df, optionally selecting alpha by valid AUC."""
    common.assert_no_target_leakage(MOSTPOP_FEATURES)
    global_ctr = float(train_df["clk"].mean())
    stats = train_df.groupby("adgroup_id")["clk"].agg(clicks="sum", count="count")

    def _build(alpha: float) -> MostPopModel:
        smoothed = (stats["clicks"] + alpha * global_ctr) / (stats["count"] + alpha)
        return MostPopModel(alpha=float(alpha), global_ctr=global_ctr, ad_scores=smoothed)

    if valid_df is None or len(alphas) == 1:
        return _build(alphas[0])

    best_model = None
    best_auc = -1.0
    for alpha in alphas:
        model = _build(alpha)
        scores = model.predict(valid_df)
        metrics = common.evaluate_predictions(valid_df, scores)
        LOGGER.info("MostPop alpha=%.1f | valid AUC=%.4f NDCG@10=%.4f", alpha, metrics["AUC"], metrics["NDCG@10"])
        if metrics["AUC"] > best_auc:
            best_auc = metrics["AUC"]
            best_model = model
    assert best_model is not None
    LOGGER.info("Selected MostPop alpha=%.1f (valid AUC=%.4f)", best_model.alpha, best_auc)
    return best_model


def _build_ad_texts(df: pd.DataFrame, price_edges: np.ndarray) -> list[str]:
    """Build structured ad documents from cate_id, brand, price tier, and campaign_id."""
    tiers = common.price_tier_indices(df["price"], price_edges)
    cates = df["cate_id"].to_numpy()
    brands = df["brand"].to_numpy()
    camps = df["campaign_id"].to_numpy()
    docs: list[str] = []
    for c, b, t, k in zip(cates, brands, tiers, camps):
        if b != 0:
            docs.append(f"cate_{c} brand_{b} tier_{t} camp_{k}")
        else:
            docs.append(f"cate_{c} tier_{t} camp_{k}")
    return docs


def _build_user_texts(df: pd.DataFrame, use_btag_repeat: bool = True) -> list[str]:
    """Build user history documents from cate_his and brand_his (optionally weighted by btag_his)."""
    docs: list[str] = []
    btag_mult = {1: 1, 2: 3, 3: 2, 4: 4}
    for btags, cates, brands in zip(df["btag_his"], df["cate_his"], df["brand_his"]):
        tokens: list[str] = []
        if use_btag_repeat and len(btags) == len(cates):
            for bt, c, b in zip(btags, cates, brands):
                rep = btag_mult.get(int(bt), 1)
                c_tok = f"cate_{int(c)}"
                tokens.extend([c_tok] * rep)
                if int(b) != 0:
                    tokens.extend([f"brand_{int(b)}"] * rep)
        else:
            for c in cates:
                tokens.append(f"cate_{int(c)}")
            for b in brands:
                if int(b) != 0:
                    tokens.append(f"brand_{int(b)}")
        docs.append(" ".join(tokens))
    return docs


@dataclass
class TfidfContentModel:
    """Content-based TF-IDF cosine similarity recommender."""

    vectorizer: TfidfVectorizer
    price_edges: np.ndarray
    use_btag_repeat: bool = True
    min_df: int = 1

    def score_batch(self, df: pd.DataFrame, batch_size: int = 100_000) -> np.ndarray:
        """Compute cosine similarity between user history profile and candidate ad."""
        common.assert_no_target_leakage(TFIDF_FEATURES)
        n = len(df)
        scores = np.zeros(n, dtype=np.float64)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            sub = df.iloc[start:end]
            ad_vecs = self.vectorizer.transform(_build_ad_texts(sub, self.price_edges))
            user_vecs = self.vectorizer.transform(
                _build_user_texts(sub, use_btag_repeat=self.use_btag_repeat)
            )
            # Both matrices are L2-normalized by TfidfVectorizer(norm='l2'),
            # so row-wise inner product equals cosine similarity in [0, 1].
            sim = np.asarray(ad_vecs.multiply(user_vecs).sum(axis=1)).ravel()
            scores[start:end] = sim
        return scores

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict cosine similarity scores for df."""
        return self.score_batch(df)


def fit_tfidf(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None = None,
    sublinear_options: Sequence[bool] = (True, False),
    btag_options: Sequence[bool] = (True, False),
) -> TfidfContentModel:
    """Fit TF-IDF vectorizer on unique train ads only and optionally tune on valid."""
    common.assert_no_target_leakage(TFIDF_FEATURES)
    edges = common.fit_price_edges(train_df)
    unique_ads = train_df.drop_duplicates("adgroup_id")
    ad_docs = _build_ad_texts(unique_ads, edges)

    configs: list[tuple[bool, bool]] = [
        (sub_tf, use_bt)
        for sub_tf in sublinear_options
        for use_bt in btag_options
    ]

    if valid_df is None or len(configs) == 1:
        sub_tf, use_bt = configs[0]
        vec = TfidfVectorizer(token_pattern=r"[^\s]+", lowercase=False, sublinear_tf=sub_tf, min_df=1)
        vec.fit(ad_docs)
        return TfidfContentModel(vectorizer=vec, price_edges=edges, use_btag_repeat=use_bt)

    best_model = None
    best_auc = -1.0
    # Fit vectorizers per unique sublinear_tf
    vec_cache: dict[bool, TfidfVectorizer] = {}
    for sub_tf in sublinear_options:
        vec = TfidfVectorizer(token_pattern=r"[^\s]+", lowercase=False, sublinear_tf=sub_tf, min_df=1)
        vec.fit(ad_docs)
        vec_cache[sub_tf] = vec

    for sub_tf, use_bt in configs:
        model = TfidfContentModel(
            vectorizer=vec_cache[sub_tf],
            price_edges=edges,
            use_btag_repeat=use_bt,
        )
        scores = model.predict(valid_df)
        metrics = common.evaluate_predictions(valid_df, scores)
        LOGGER.info(
            "TF-IDF sublinear_tf=%s btag_repeat=%s | valid AUC=%.4f NDCG@10=%.4f",
            sub_tf,
            use_bt,
            metrics["AUC"],
            metrics["NDCG@10"],
        )
        if metrics["AUC"] > best_auc:
            best_auc = metrics["AUC"]
            best_model = model
    assert best_model is not None
    LOGGER.info(
        "Selected TF-IDF sublinear_tf=%s btag_repeat=%s (valid AUC=%.4f)",
        best_model.vectorizer.sublinear_tf,
        best_model.use_btag_repeat,
        best_auc,
    )
    return best_model


def run_baselines(seed: int = dp_config.SEED, save_ckpt: bool = True) -> dict[str, dict[str, float]]:
    """Train, evaluate on test, and save predictions/checkpoints for MostPop and TF-IDF."""
    common.setup_logging()
    common.set_seed(seed)
    train_df, valid_df, test_df = common.load_splits()

    results: dict[str, dict[str, float]] = {}

    mostpop = fit_mostpop(train_df, valid_df=valid_df)
    mp_scores = mostpop.predict(test_df)
    common.save_predictions(
        pd.DataFrame({"row_id": test_df["row_id"], "score": mp_scores}),
        variant="mostpop",
        seed=seed,
    )
    if save_ckpt:
        common.save_checkpoint(mostpop, f"mostpop_seed{seed}.pkl")
    results["mostpop"] = common.evaluate_predictions(test_df, mp_scores, seed=seed)

    tfidf = fit_tfidf(train_df, valid_df=valid_df)
    tf_scores = tfidf.predict(test_df)
    common.save_predictions(
        pd.DataFrame({"row_id": test_df["row_id"], "score": tf_scores}),
        variant="tfidf",
        seed=seed,
    )
    if save_ckpt:
        common.save_checkpoint(tfidf, f"tfidf_seed{seed}.pkl")
    results["tfidf"] = common.evaluate_predictions(test_df, tf_scores, seed=seed)

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Run MostPop and TF-IDF baseline models.")
    ap.add_argument("--seed", type=int, default=dp_config.SEED)
    args = ap.parse_args()
    res = run_baselines(seed=args.seed)
    for name, metrics in res.items():
        print(name, {k: round(v, 4) if np.isfinite(v) else v for k, v in metrics.items()})


if __name__ == "__main__":
    main()
