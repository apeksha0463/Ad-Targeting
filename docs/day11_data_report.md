# Day 11 data report

> **How this file is produced.** `python -m data_pipeline.build_day11` rewrites this
> file from `data/day11/stats.json`, with every count measured on the chronological
> split. Until that run is committed, the numbers below come from the existing 5%
> sample in `data/processed` (same users, same seed 42; see
> `reports/eda/eda_summary.md`). Rows marked **(derived)** follow from those counts
> and the split rule. Rows marked **(on build)** are only known after the build.

## 1. Source and sampling

| item | value |
|---|---|
| dataset | `reczoo/TaobaoAd_x1` (Alibaba display-ad click log, 2017-05-06 to 2017-05-13) |
| raw files | `train.csv` (days 1-7), `test.csv` (day 8), MD5-checked by `data_pipeline/download.py` |
| sampling unit | userid, deterministic hash (`data_pipeline.prepare.keep_user`) |
| user fraction | 0.05 |
| **sampling seed** | **42** (`data_pipeline/config.py: SEED`) |
| val fraction | 0.10 = the *last* 10% of days 1-7 by `event_idx` |

## 2. Dataset counts

Sampled rows (seed 42, 5% of users): **1,090,658** rows from days 1-7 and **153,900** rows from day 8.

| split | rows | users | ads | CTR | rule |
|---|---|---|---|---|---|
| train | 981,592 (derived) | (on build) | (on build) | (on build) | first 90% of days 1-7 by `event_idx` |
| val | 109,066 (derived) | (on build) | (on build) | (on build) | last 10% of days 1-7 by `event_idx` |
| test | 153,900 | 18,413 | 70,297 | 5.15% | day 8 |
| days 1-7 total | 1,090,658 | 50,165 | 229,447 | 5.18% | |

The derived rows assume the cleaner drops nothing. The EDA found 0 missing values and 0
exact duplicates; `stats.json -> cleaning` reports the exact counts.

## 3. Cleaning (`data_pipeline/clean.py`)

| step | rule |
|---|---|
| null IDs | rows with a null `userid/adgroup_id/cate_id/campaign_id/customer` are dropped and counted |
| labels | `clk` not in {0, 1} is dropped |
| brand | missing -> 0 (the dataset's "unknown brand" code) |
| profile fields | missing -> 0 (unknown) |
| price | clipped to [0, 1], missing -> median |
| duplicates | exact duplicates over the 21 raw columns are dropped (first kept) |
| order | every row gets `event_idx` = its position in train.csv; for test.csv, its position + the number of rows in train.csv |

## 4. Join coverage % (multi-modal fusion)

Each impression joins 4 views: tabular (user profile + ad metadata), sequence (btag/cate/brand
history), text (`ad_text`) and vector (64-d ad embedding: TF-IDF + one-hot -> SVD, fitted on
train ads only).

| join / modality | days 1-7 (5% sample) | val / test |
|---|---|---|
| ad_text | 100% (generated for every ad) | 100% |
| ad embedding | 100% (cold ads embedded from metadata) | 100% |
| behaviour history non-empty | 99.85% | (on build) |
| brand known (`brand != 0`) | 69.3% | (on build) |
| city level known | 73.19% | (on build) |
| user profile in train | 100% | (on build) |
| ad in train catalog (warm) | 100% | (on build): the rest are the cold rows |

## 5. Train exposure (already measured on the 5% sample, train only)

From `reranking/bias_audit.json`: 229,447 ads, 981,915 impressions, 50,838 clicks;
Gini of impressions **0.6242**; top 1% of ads get 21.7% of impressions; 47.4% of ads were shown once.

## 6. Cold-start isolation

`val_cold.parquet` and `test_cold.parquet` hold rows whose ad never appears in train;
`*_warm.parquet` hold the rest. Counts are in `stats.json -> cold_start` (on build).

## 7. Automated proof

```
python -m data_pipeline.build_day11            # writes data/day11 + this report
python -m data_pipeline.verify_day11           # 0 null IDs, train.max < val.min < test.min, cold isolated
pytest -q tests/test_day11_pipeline.py         # same checks on synthetic raw data (no download)
```

## 8. Limitations

- TaobaoAd_x1 has no timestamp column. Day 8 (test) really is later; within days 1-7 the raw
  file order (`event_idx`) stands in for time.
- The btag code meanings in `config.py` are assumed.
- All IDs are anonymised, so `ad_text` carries no real-world meaning.
- No secrets are stored in the repo: connection settings come from `.env` (template:
  `.env.example`), and `tests/test_no_secrets.py` scans every tracked file.
