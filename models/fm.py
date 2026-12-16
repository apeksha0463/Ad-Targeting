"""PyTorch Factorization Machine for click prediction."""
from __future__ import annotations

import argparse
import copy
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_pipeline import config as dp_config
from models import common

LOGGER = logging.getLogger("models.fm")

FM_PROFILE_COLS: tuple[str, ...] = common.USER_PROFILE_COLS
FM_AD_COLS: tuple[str, ...] = common.AD_CAT_COLS
FM_CONTEXT_COLS: tuple[str, ...] = common.CONTEXT_CAT_COLS
FM_RAW_FEATURE_COLS: tuple[str, ...] = (
    *FM_PROFILE_COLS,
    *FM_AD_COLS,
    "price",
    *FM_CONTEXT_COLS,
)
FM_FIELD_NAMES: tuple[str, ...] = (
    *FM_PROFILE_COLS,
    *FM_AD_COLS,
    "price_bucket",
    *FM_CONTEXT_COLS,
)


class FactorizationMachine(nn.Module):
    """Second-order Factorization Machine with global bias, linear weights, and dot interactions."""

    def __init__(self, total_vocab_size: int, emb_dim: int = 16, dropout: float = 0.0) -> None:
        super().__init__()
        self.total_vocab_size = total_vocab_size
        self.emb_dim = emb_dim
        self.bias = nn.Parameter(torch.zeros(1))
        self.linear_emb = nn.Embedding(total_vocab_size, 1)
        self.factor_emb = nn.Embedding(total_vocab_size, emb_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        nn.init.zeros_(self.linear_emb.weight)
        nn.init.normal_(self.factor_emb.weight, mean=0.0, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw click logits for categorical index batch x of shape (B, F)."""
        linear = self.linear_emb(x).sum(dim=1).squeeze(-1) + self.bias
        v = self.dropout(self.factor_emb(x))  # (B, F, K)
        sum_of_v = v.sum(dim=1)
        sq_of_sum = sum_of_v * sum_of_v
        sum_of_sq = (v * v).sum(dim=1)
        interaction = 0.5 * (sq_of_sum - sum_of_sq).sum(dim=1)
        return linear + interaction


@dataclass
class FMFeatureEncoder:
    """Train-fitted categorical index encoder with unknown/rare bucket (offset + 0)."""

    field_names: tuple[str, ...]
    field_vocabs: dict[str, dict[int, int]]
    field_offsets: dict[str, int]
    price_edges: np.ndarray
    total_vocab_size: int
    min_freq: int

    @classmethod
    def fit(cls, train_df: pd.DataFrame, min_freq: int = 2) -> "FMFeatureEncoder":
        """Fit per-field vocabularies and price quantile edges on train_df only."""
        common.assert_no_target_leakage(FM_RAW_FEATURE_COLS)
        edges = common.fit_price_edges(train_df)
        price_buckets = common.price_tier_indices(train_df["price"], edges)

        field_vocabs: dict[str, dict[int, int]] = {}
        field_offsets: dict[str, int] = {}
        offset = 0

        for name in FM_FIELD_NAMES:
            if name == "price_bucket":
                series = pd.Series(price_buckets)
            else:
                series = train_df[name]
            vc = series.value_counts()
            # Keep values appearing >= min_freq; reserve index 0 for <UNK>/<RARE>
            kept = vc[vc >= min_freq].index.to_numpy()
            vocab = {int(val): idx + 1 for idx, val in enumerate(kept)}
            field_vocabs[name] = vocab
            field_offsets[name] = offset
            offset += len(vocab) + 1

        LOGGER.info(
            "FM encoder fitted (min_freq=%d): %d fields, total_vocab=%d",
            min_freq,
            len(FM_FIELD_NAMES),
            offset,
        )
        return cls(
            field_names=FM_FIELD_NAMES,
            field_vocabs=field_vocabs,
            field_offsets=field_offsets,
            price_edges=edges,
            total_vocab_size=offset,
            min_freq=min_freq,
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Encode df into int64 array of shape (len(df), num_fields)."""
        common.assert_no_target_leakage(FM_RAW_FEATURE_COLS)
        n = len(df)
        out = np.zeros((n, len(self.field_names)), dtype=np.int64)
        price_buckets = common.price_tier_indices(df["price"], self.price_edges)

        for col_idx, name in enumerate(self.field_names):
            vocab = self.field_vocabs[name]
            offset = self.field_offsets[name]
            if name == "price_bucket":
                s = pd.Series(price_buckets)
            else:
                s = df[name]
            mapped = s.map(vocab).fillna(0).to_numpy(dtype=np.int64)
            out[:, col_idx] = mapped + offset
        return out


@dataclass
class FMRunner:
    """Bundled FM encoder + trained PyTorch model for inference and checkpointing."""

    model: FactorizationMachine
    encoder: FMFeatureEncoder
    best_valid_auc: float
    best_epoch: int

    def predict(self, df: pd.DataFrame, batch_size: int = 16384) -> np.ndarray:
        """Predict click probabilities in [0, 1] for df."""
        self.model.eval()
        x_np = self.encoder.transform(df)
        preds = np.empty(len(df), dtype=np.float64)
        with torch.no_grad():
            for start in range(0, len(df), batch_size):
                end = min(start + batch_size, len(df))
                xb = torch.from_numpy(x_np[start:end])
                logits = self.model(xb)
                preds[start:end] = torch.sigmoid(logits).cpu().numpy()
        return preds

    def save(self, filename: str, ckpt_dir: str | Path = common.DEFAULT_CKPT_DIR) -> Path:
        """Save FM weights and encoder metadata as a .pt checkpoint."""
        payload = {
            "state_dict": self.model.state_dict(),
            "emb_dim": self.model.emb_dim,
            "total_vocab_size": self.model.total_vocab_size,
            "encoder": self.encoder,
            "best_valid_auc": self.best_valid_auc,
            "best_epoch": self.best_epoch,
        }
        return common.save_checkpoint(payload, filename, ckpt_dir=ckpt_dir)

    @classmethod
    def load(
        cls,
        filename: str,
        ckpt_dir: str | Path = common.DEFAULT_CKPT_DIR,
    ) -> "FMRunner":
        """Load a saved FM .pt checkpoint."""
        payload: dict[str, Any] = common.load_checkpoint(filename, ckpt_dir=ckpt_dir)
        model = FactorizationMachine(
            total_vocab_size=int(payload["total_vocab_size"]),
            emb_dim=int(payload["emb_dim"]),
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return cls(
            model=model,
            encoder=payload["encoder"],
            best_valid_auc=float(payload["best_valid_auc"]),
            best_epoch=int(payload["best_epoch"]),
        )


def train_fm(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    seed: int = dp_config.SEED,
    emb_dim: int = 16,
    min_freq: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 4096,
    max_epochs: int = 12,
    patience: int = 2,
    dropout: float = 0.1,
) -> FMRunner:
    """Train PyTorch Factorization Machine with BCE loss and early stopping on valid AUC."""
    common.set_seed(seed)
    common.assert_no_target_leakage(FM_RAW_FEATURE_COLS)

    encoder = FMFeatureEncoder.fit(train_df, min_freq=min_freq)
    x_train = torch.from_numpy(encoder.transform(train_df))
    y_train = torch.from_numpy(train_df["clk"].to_numpy(dtype=np.float32))

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    model = FactorizationMachine(
        total_vocab_size=encoder.total_vocab_size,
        emb_dim=emb_dim,
        dropout=dropout,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_auc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_rows = 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
            total_rows += len(yb)

        runner_view = FMRunner(model=model, encoder=encoder, best_valid_auc=best_auc, best_epoch=best_epoch)
        valid_scores = runner_view.predict(valid_df)
        metrics = common.evaluate_predictions(valid_df, valid_scores, seed=seed)
        LOGGER.info(
            "FM epoch %02d | train_bce=%.4f | valid AUC=%.4f NDCG@10=%.4f LogLoss=%.4f",
            epoch,
            total_loss / max(total_rows, 1),
            metrics["AUC"],
            metrics["NDCG@10"],
            metrics["LogLoss"],
        )

        if metrics["AUC"] > best_auc + 1e-4:
            best_auc = metrics["AUC"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                LOGGER.info(
                    "FM early stopping at epoch %d (best valid AUC=%.4f at epoch %d)",
                    epoch,
                    best_auc,
                    best_epoch,
                )
                break

    model.load_state_dict(best_state)
    model.eval()
    return FMRunner(
        model=model,
        encoder=encoder,
        best_valid_auc=best_auc,
        best_epoch=best_epoch,
    )


def run_fm(seed: int = dp_config.SEED, save_ckpt: bool = True) -> dict[str, float]:
    """Train FM, evaluate on test, save prediction CSV and .pt checkpoint."""
    common.setup_logging()
    common.set_seed(seed)
    cols = ["row_id", "userid", "clk", *FM_RAW_FEATURE_COLS]
    train_df, valid_df, test_df = common.load_splits(columns=cols)

    runner = train_fm(train_df, valid_df, seed=seed)
    test_scores = runner.predict(test_df)
    common.save_predictions(
        pd.DataFrame({"row_id": test_df["row_id"], "score": test_scores}),
        variant="fm",
        seed=seed,
    )
    if save_ckpt:
        runner.save(f"fm_seed{seed}.pt")
    return common.evaluate_predictions(test_df, test_scores, seed=seed)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run PyTorch Factorization Machine.")
    ap.add_argument("--seed", type=int, default=dp_config.SEED)
    args = ap.parse_args()
    metrics = run_fm(seed=args.seed)
    print("fm", {k: round(v, 4) if np.isfinite(v) else v for k, v in metrics.items()})


if __name__ == "__main__":
    main()
