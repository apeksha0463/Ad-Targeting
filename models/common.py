"""Shared data loading, seeding, prediction saving, evaluation, and checkpointing."""
from __future__ import annotations

import logging
import os
import pickle
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from data_pipeline import features as dp_features
from evaluation.metrics import evaluate as atif_evaluate

LOGGER = logging.getLogger("models")

DEFAULT_DATA_DIR = Path("data/processed")
DEFAULT_PRED_DIR = Path("predictions")
DEFAULT_CKPT_DIR = Path("models/checkpoints")
DEFAULT_REPORTS_DIR = Path("reports")

TARGET_COLS: tuple[str, ...] = ("clk", "engagement_score")

USER_PROFILE_COLS: tuple[str, ...] = (
    "cms_segid",
    "cms_group_id",
    "final_gender_code",
    "age_level",
    "pvalue_level",
    "shopping_level",
    "occupation",
    "new_user_class_level",
)

AD_CAT_COLS: tuple[str, ...] = (
    "adgroup_id",
    "cate_id",
    "campaign_id",
    "customer",
    "brand",
)

CONTEXT_CAT_COLS: tuple[str, ...] = (
    "pid",
    "btag",
)

SEQ_COLS: tuple[str, ...] = tuple(dp_features.SEQ_COLS)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure consistent module-level logging."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )


def assert_no_target_leakage(feature_cols: Iterable[str]) -> None:
    """Raise ValueError if any target column appears in model input features."""
    bad = [c for c in feature_cols if c in TARGET_COLS]
    if bad:
        raise ValueError(f"Target leakage detected in feature list: {bad}")


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch (if installed) random seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_split(
    split: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load a processed parquet split ('train', 'valid', or 'test')."""
    if split not in {"train", "valid", "test"}:
        raise ValueError(f"Unknown split '{split}'; expected 'train', 'valid', or 'test'")
    path = Path(data_dir) / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Processed split not found: {path}")
    return pd.read_parquet(path, columns=list(columns) if columns is not None else None)


def load_splits(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, valid, and test DataFrames from data_dir."""
    return (
        load_split("train", data_dir=data_dir, columns=columns),
        load_split("valid", data_dir=data_dir, columns=columns),
        load_split("test", data_dir=data_dir, columns=columns),
    )


def fit_price_edges(train_df: pd.DataFrame) -> np.ndarray:
    """Compute price quantile edges on train using Atif's helper."""
    return dp_features.price_edges(train_df)


def price_tier_indices(prices: pd.Series | np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Map prices to integer tier indices [0..3] using train-fitted edges."""
    arr = np.asarray(prices, dtype=float)
    return np.searchsorted(edges, arr, side="right")


def price_tier_labels(prices: pd.Series | np.ndarray, edges: np.ndarray) -> list[str]:
    """Map prices to Atif's tier label strings ('budget'..'premium')."""
    idx = price_tier_indices(prices, edges)
    return [dp_features.TIERS[i] for i in idx]


def save_predictions(
    df: pd.DataFrame,
    variant: str,
    seed: int,
    pred_dir: str | Path = DEFAULT_PRED_DIR,
) -> Path:
    """Save test predictions to predictions/<variant>__seed<N>.csv with columns row_id,score."""
    if "row_id" not in df.columns or "score" not in df.columns:
        raise ValueError("df must contain 'row_id' and 'score' columns")
    out = df[["row_id", "score"]].copy()
    out["row_id"] = out["row_id"].astype("int64")
    out["score"] = out["score"].astype("float64")
    if not np.isfinite(out["score"]).all():
        raise ValueError(f"Predictions for {variant} (seed={seed}) contain NaN or inf")
    if out["row_id"].duplicated().any():
        raise ValueError(f"Predictions for {variant} (seed={seed}) contain duplicate row_id")

    out_dir = Path(pred_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{variant}__seed{seed}.csv"
    out.to_csv(out_path, index=False)
    LOGGER.info("Saved predictions (%d rows) to %s", len(out), out_path)
    return out_path


def evaluate_predictions(
    df: pd.DataFrame,
    scores: np.ndarray | pd.Series | Sequence[float],
    ks: tuple[int, ...] = (5, 10),
    seed: int = 0,
) -> dict[str, float]:
    """Evaluate scores against clk using Atif's evaluation.metrics.evaluate."""
    return atif_evaluate(df["userid"], df["clk"], scores, ks=ks, seed=seed)


def save_checkpoint(
    obj: Any,
    filename: str,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
) -> Path:
    """Save a model artifact to models/checkpoints/<filename>."""
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    if path.suffix in {".pt", ".pth"}:
        import torch

        torch.save(obj, path)
    else:
        with open(path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    LOGGER.info("Saved checkpoint to %s", path)
    return path


def load_checkpoint(
    filename: str,
    ckpt_dir: str | Path = DEFAULT_CKPT_DIR,
    map_location: str = "cpu",
) -> Any:
    """Load a saved model artifact from models/checkpoints/<filename>."""
    path = Path(ckpt_dir) / filename
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if path.suffix in {".pt", ".pth"}:
        import torch

        return torch.load(path, map_location=map_location, weights_only=False)
    with open(path, "rb") as f:
        return pickle.load(f)
