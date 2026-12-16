"""Unit tests for the models/ ranking module."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from models import baselines, cf, coldstart, common, fm


def _make_synthetic_df(n_rows: int = 80, seed: int = 0, offset_ids: int = 0) -> pd.DataFrame:
    """Create a small synthetic dataframe matching processed parquet schema."""
    rng = np.random.default_rng(seed)
    users = rng.integers(100 + offset_ids, 112 + offset_ids, size=n_rows)
    ads = rng.integers(200 + offset_ids, 215 + offset_ids, size=n_rows)
    cates = rng.integers(1, 6, size=n_rows)
    brands = rng.choice([0, 11, 22, 33], size=n_rows)
    camps = rng.integers(500, 510, size=n_rows)
    custs = rng.integers(600, 610, size=n_rows)
    prices = rng.uniform(0.01, 1.0, size=n_rows)
    clk = rng.binomial(1, 0.25, size=n_rows)
    # Ensure both classes appear
    clk[0] = 0
    clk[1] = 1

    btag_his = [[1, 2, 1] for _ in range(n_rows)]
    cate_his = [[int(c), int((c % 5) + 1), int(c)] for c in cates]
    brand_his = [[int(b), 0, 11] for b in brands]

    return pd.DataFrame(
        {
            "row_id": np.arange(n_rows, dtype=np.int64),
            "clk": clk.astype(np.int64),
            "engagement_score": clk.astype(np.float64) * 0.7,
            "userid": users.astype(np.int64),
            "cms_segid": rng.integers(0, 10, size=n_rows, dtype=np.int64),
            "cms_group_id": rng.integers(0, 5, size=n_rows, dtype=np.int64),
            "final_gender_code": rng.integers(1, 3, size=n_rows, dtype=np.int64),
            "age_level": rng.integers(0, 7, size=n_rows, dtype=np.int64),
            "pvalue_level": rng.integers(0, 4, size=n_rows, dtype=np.int64),
            "shopping_level": rng.integers(1, 4, size=n_rows, dtype=np.int64),
            "occupation": rng.integers(0, 2, size=n_rows, dtype=np.int64),
            "new_user_class_level": rng.integers(0, 5, size=n_rows, dtype=np.int64),
            "adgroup_id": ads.astype(np.int64),
            "cate_id": cates.astype(np.int64),
            "campaign_id": camps.astype(np.int64),
            "customer": custs.astype(np.int64),
            "brand": brands.astype(np.int64),
            "price": prices.astype(np.float64),
            "pid": rng.integers(0, 2, size=n_rows, dtype=np.int64),
            "btag": np.ones(n_rows, dtype=np.int64),
            "btag_his": btag_his,
            "cate_his": cate_his,
            "brand_his": brand_his,
        }
    )


def test_no_target_columns_in_feature_lists() -> None:
    """Ensure clk and engagement_score never appear in any model feature list."""
    feature_lists = [
        common.USER_PROFILE_COLS,
        common.AD_CAT_COLS,
        common.CONTEXT_CAT_COLS,
        common.SEQ_COLS,
        baselines.MOSTPOP_FEATURES,
        baselines.TFIDF_FEATURES,
        cf.CF_FEATURES,
        fm.FM_RAW_FEATURE_COLS,
        fm.FM_FIELD_NAMES,
        coldstart.COLDSTART_FEATURES,
    ]
    for cols in feature_lists:
        common.assert_no_target_leakage(cols)
        assert "clk" not in cols
        assert "engagement_score" not in cols

    with pytest.raises(ValueError):
        common.assert_no_target_leakage(["cate_id", "clk"])
    with pytest.raises(ValueError):
        common.assert_no_target_leakage(["brand", "engagement_score"])


def test_prediction_csv_format_and_row_count(tmp_path: Path) -> None:
    """Saved prediction CSV must have exact columns row_id,score and exact row count."""
    test_df = _make_synthetic_df(n_rows=45, seed=7)
    model = baselines.fit_mostpop(_make_synthetic_df(n_rows=80, seed=1))
    scores = model.predict(test_df)

    out_path = common.save_predictions(
        pd.DataFrame({"row_id": test_df["row_id"], "score": scores}),
        variant="mostpop_test",
        seed=42,
        pred_dir=tmp_path,
    )
    assert out_path.name == "mostpop_test__seed42.csv"
    loaded = pd.read_csv(out_path)
    assert list(loaded.columns) == ["row_id", "score"]
    assert len(loaded) == len(test_df)
    assert np.isfinite(loaded["score"]).all()


def test_mostpop_deterministic_for_fixed_seed() -> None:
    """MostPop scores must be identical across repeated runs with a fixed seed."""
    train_df = _make_synthetic_df(n_rows=100, seed=10)
    valid_df = _make_synthetic_df(n_rows=40, seed=11)
    test_df = _make_synthetic_df(n_rows=50, seed=12)

    common.set_seed(42)
    m1 = baselines.fit_mostpop(train_df, valid_df=valid_df)
    s1 = m1.predict(test_df)

    common.set_seed(42)
    m2 = baselines.fit_mostpop(train_df, valid_df=valid_df)
    s2 = m2.predict(test_df)

    np.testing.assert_allclose(s1, s2, rtol=0.0, atol=0.0)


def test_coldstart_returns_finite_score_for_unseen_ids(tmp_path: Path) -> None:
    """ColdStartModel must return finite scores for unseen user/ad/category/brand/campaign IDs."""
    train_df = _make_synthetic_df(n_rows=120, seed=20, offset_ids=0)
    model = coldstart.fit_coldstart(train_df)

    # Completely unseen user and ad, plus unseen metadata IDs
    s_single = model.score_single_unseen(
        cate_id=99999,
        brand=88888,
        campaign_id=77777,
        price=0.5,
        age_level=3,
        final_gender_code=2,
        cms_segid=5,
    )
    assert np.isfinite(s_single)
    assert 0.0 < s_single < 1.0

    # Batch with unseen users, unseen ads, and mixed rows
    unseen_df = _make_synthetic_df(n_rows=30, seed=21, offset_ids=50000)
    batch_scores = model.predict(unseen_df)
    assert batch_scores.shape == (len(unseen_df),)
    assert np.isfinite(batch_scores).all()

    # Checkpoint round-trip
    ckpt_path = common.save_checkpoint(model, "coldstart_unit.pkl", ckpt_dir=tmp_path)
    assert ckpt_path.exists()
    reloaded = common.load_checkpoint("coldstart_unit.pkl", ckpt_dir=tmp_path)
    np.testing.assert_allclose(batch_scores, reloaded.predict(unseen_df))


def test_fm_forward_pass_shape_and_checkpoint(tmp_path: Path) -> None:
    """FM forward pass returns (B,) logits and encoder+checkpoint round-trip works."""
    train_df = _make_synthetic_df(n_rows=100, seed=30)
    valid_df = _make_synthetic_df(n_rows=30, seed=31)

    encoder = fm.FMFeatureEncoder.fit(train_df, min_freq=1)
    x_np = encoder.transform(valid_df)
    assert x_np.shape == (len(valid_df), len(fm.FM_FIELD_NAMES))

    model = fm.FactorizationMachine(total_vocab_size=encoder.total_vocab_size, emb_dim=8)
    xb = torch.from_numpy(x_np)
    logits = model(xb)
    assert logits.shape == (len(valid_df),)
    assert torch.isfinite(logits).all()

    runner = fm.train_fm(train_df, valid_df, seed=42, emb_dim=8, min_freq=1, max_epochs=2, batch_size=32)
    preds = runner.predict(valid_df)
    assert preds.shape == (len(valid_df),)
    assert np.isfinite(preds).all()
    assert ((preds >= 0.0) & (preds <= 1.0)).all()

    runner.save("fm_unit.pt", ckpt_dir=tmp_path)
    loaded = fm.FMRunner.load("fm_unit.pt", ckpt_dir=tmp_path)
    np.testing.assert_allclose(preds, loaded.predict(valid_df), atol=1e-6)

    runner.save("fm_seed42.pt", ckpt_dir=tmp_path)
    loaded_by_variant = common.load_checkpoint("fm", ckpt_dir=tmp_path, seed=42)
    np.testing.assert_allclose(preds, loaded_by_variant.predict(valid_df), atol=1e-6)


def test_cf_unseen_fallback_returns_finite_scores() -> None:
    """Cornac CF models must fall back cleanly to default_score on unseen users/ads."""
    train_df = _make_synthetic_df(n_rows=120, seed=40, offset_ids=0)
    unseen_df = _make_synthetic_df(n_rows=20, seed=41, offset_ids=9000)

    svd_model = cf.fit_svd(
        train_df,
        valid_df=None,
        seed=42,
        min_user_impr=1,
        min_item_impr=1,
        k_candidates=(4,),
        reg_candidates=(0.05,),
    )
    scores = svd_model.predict(unseen_df)
    assert scores.shape == (len(unseen_df),)
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(scores, np.full(len(unseen_df), svd_model.default_score))


def test_hit_rate_at_k_handmade_example() -> None:
    """Verify hit_rate_at_k on a hand-made example (users with >=1 click in top-k)."""
    df = pd.DataFrame(
        {
            # User 1: 2 clicks, highest-scoring click is at rank 1 -> Hit@2 = 1.0 (Recall@2 = 0.5)
            # User 2: 1 click, placed at rank 3 -> Hit@2 = 0.0
            # User 3: 0 clicks -> excluded from denominator (same as Recall@k)
            "userid": [1, 1, 1, 2, 2, 2, 3, 3],
            "clk": [1, 0, 1, 0, 0, 1, 0, 0],
            "score": [0.9, 0.5, 0.1, 0.8, 0.7, 0.2, 0.9, 0.1],
        }
    )
    assert common.hit_rate_at_k(df, k=2, seed=0) == pytest.approx(0.5)
    assert common.hit_rate_at_k(df, scores=df["score"].to_numpy(), k=1, seed=0) == pytest.approx(0.5)
    assert common.hit_rate_at_k(df, k=3, seed=0) == pytest.approx(1.0)
