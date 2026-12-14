"""Build the files the UI developer needs, in one folder (default ui_data/).

    python -m data_pipeline.ui_subset

Writes:
  ui_test_subset.parquet   test rows (original row_id, all columns) for ~150 users
  ad_exposure.parquet/.csv adgroup_id, train_impressions, train_clicks (full train split)
  content_matrix.npz, content_matrix_ads.parquet   copied from data/processed
and prints a check of every condition the UI test needs.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def pick(rng, users, k):
    users = np.array(sorted(users))
    if len(users) == 0 or k <= 0:
        return []
    return list(rng.choice(users, size=min(k, len(users)), replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out", default="ui_data")
    ap.add_argument("--users", type=int, default=150, help="target number of users")
    ap.add_argument("--max-rows", type=int, default=200, help="skip users with more test rows")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    data, out = Path(a.data_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    train = pd.read_parquet(data / "train.parquet", columns=["userid", "adgroup_id", "clk"])
    test = pd.read_parquet(data / "test.parquet")

    # 1. ad exposure table (train split only)
    exp = (train.groupby("adgroup_id")
           .agg(train_impressions=("clk", "size"), train_clicks=("clk", "sum"))
           .reset_index())
    exp.to_parquet(out / "ad_exposure.parquet", index=False)
    exp.to_csv(out / "ad_exposure.csv", index=False)

    # 2. per-user facts about the test rows
    new_user = ~test.userid.isin(set(train.userid))
    new_ad = ~test.adgroup_id.isin(set(exp.adgroup_id))
    uid = test.userid
    ads_per_adv = (test.drop_duplicates(["userid", "customer", "adgroup_id"])
                   .groupby(["userid", "customer"]).size().groupby("userid").max())
    st = pd.DataFrame({
        "rows": uid.groupby(uid).size(),
        "new_user": new_user.groupby(uid).first(),
        "has_new_ad": new_ad.groupby(uid).any(),
        "has_brand0": (test.brand == 0).groupby(uid).any(),
        "both_pid": test.pid.groupby(uid).nunique() >= 2,
        "max_ads_per_adv": ads_per_adv})
    st = st[st.rows <= a.max_rows]

    # 3. choose users so every UI feature can be tested
    chosen = []
    cold = st[st.new_user & (st.rows >= 3)].index
    chosen += pick(rng, cold if len(cold) else st[st.new_user].index, 5)
    chosen += pick(rng, set(st[(st.rows >= 10) & ~st.new_user].index) - set(chosen), 60)
    chosen += pick(rng, set(st[(st.max_ads_per_adv >= 3) & (st.rows >= 5)].index)
                   - set(chosen), 20)
    chosen += pick(rng, set(st[st.has_new_ad & (st.rows >= 3)].index) - set(chosen), 20)
    chosen += pick(rng, set(st[st.both_pid & st.has_brand0].index) - set(chosen), 15)
    chosen += pick(rng, set(st[st.has_brand0 & (st.rows >= 3)].index) - set(chosen), 10)
    rest = set(st[st.rows >= 2].index) - set(chosen)
    chosen += pick(rng, rest, max(0, a.users - len(chosen)))
    chosen = set(chosen)

    sub = test[test.userid.isin(chosen)].sort_values("row_id").reset_index(drop=True)
    sub.to_parquet(out / "ui_test_subset.parquet", index=False)
    for f in ("content_matrix.npz", "content_matrix_ads.parquet"):
        if (data / f).exists():
            shutil.copy(data / f, out / f)

    # 4. check the conditions the UI test lists
    sst = st.loc[list(chosen)]
    b0 = sub[sub.brand == 0]
    n_new_ad_rows = int((~sub.adgroup_id.isin(set(exp.adgroup_id))).sum())
    checks = [
        ("users in subset (target 100-200)", len(chosen), 100 <= len(chosen) <= 200),
        ("rows in subset", len(sub), True),
        ("columns (should be 27)", sub.shape[1], sub.shape[1] == 27),
        ("users with 10+ rows", int((sst.rows >= 10).sum()), (sst.rows >= 10).sum() >= 1),
        ("users not in train (need 2+)", int(sst.new_user.sum()), sst.new_user.sum() >= 2),
        ("rows with an ad not in train", n_new_ad_rows, n_new_ad_rows > 0),
        ("users with 3+ ads from one advertiser", int((sst.max_ads_per_adv >= 3).sum()),
         (sst.max_ads_per_adv >= 3).sum() >= 1),
        ("rows with brand = 0", len(b0), len(b0) > 0),
        ("pid values in subset", sorted(sub.pid.unique().tolist()), sub.pid.nunique() == 2),
        ("pid values among brand = 0 rows", sorted(b0.pid.unique().tolist()),
         b0.pid.nunique() == 2),
    ]
    print(f"\nWrote files to {out}/\n")
    for name, val, ok in checks:
        print(f"{'OK  ' if ok else 'FAIL'} {name}: {val}")
    print("\nad_exposure rows:", len(exp))
    if not all(ok for _, _, ok in checks):
        print("\nSome conditions failed; try --users 200 or a different --seed, "
              "or tell the UI developer which case is missing.")


if __name__ == "__main__":
    main()