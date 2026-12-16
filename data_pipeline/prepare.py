"""Sample users, build features and write train/valid/test parquet files."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, features


def keep_user(userids, fraction, seed):
    """Deterministic pseudo-random choice per user, same for train and test."""
    key = f"{seed:016d}"[-16:]
    h = pd.util.hash_pandas_object(userids.astype("int64"), index=False,
                                   hash_key=key).to_numpy()
    # hash_key only affects strings, so mix the seed in explicitly
    h = (h ^ np.uint64(seed)) * np.uint64(0x9E3779B97F4A7C15)
    return (h >> np.uint64(11)).astype("float64") / 2**53 < fraction


def load_sample(path, fraction, seed, chunksize=500_000):
    parts = [c[keep_user(c.userid, fraction, seed)]
             for c in pd.read_csv(path, chunksize=chunksize,
                                  dtype={k: "string" for k in features.SEQ_COLS})]
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--fraction", type=float, default=config.USER_FRACTION)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()
    raw, out = Path(args.raw_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train = load_sample(raw / "train.csv", args.fraction, args.seed)
    test = load_sample(raw / "test.csv", args.fraction, args.seed)

    # test = day 8 (chronological). valid = random rows from days 1-7.
    is_valid = np.random.default_rng(args.seed).random(len(train)) < config.VALID_FRACTION
    splits = {"train": train[~is_valid], "valid": train[is_valid], "test": test}
    edges = features.price_edges(splits["train"])

    stats = {"fraction": args.fraction, "seed": args.seed}
    for name, df in splits.items():
        df = features.parse_histories(df.reset_index(drop=True))
        df = features.add_engagement_score(df)
        df = features.add_ad_text(df, edges)
        df.insert(0, "row_id", np.arange(len(df)))
        df.to_parquet(out / f"{name}.parquet", index=False)
        stats[name] = {"rows": len(df), "users": int(df.userid.nunique()),
                       "ctr": float(df.clk.mean())}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
