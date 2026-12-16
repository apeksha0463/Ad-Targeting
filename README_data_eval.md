# data_pipeline/ and evaluation/ (Ad Targeting Capstone Project)

Run from the project root (about 25 GB free disk for the raw files):

    pip install -r requirements.txt
    python -m data_pipeline.download                              # 2.4 GB zip, MD5-checked
    python -m data_pipeline.build_day11 --fraction 0.05 --seed 42 # data/day11 + docs/day11_data_report.md
    python -m data_pipeline.verify_day11                          # 21 checks
    python -m data_pipeline.eda                                   # reports/eda/

## Output (`data/day11/`)
`train / val / test.parquet` (chronological), `val_warm / val_cold / test_warm / test_cold.parquet`
(cold = ad never seen in train), `ads.parquet` (catalog with 64-d embedding), `users.parquet`,
`stats.json`. Columns: the 21 original ones with histories parsed to integer lists, plus
`row_id, event_idx, hist_len, cate_affinity, brand_affinity, engagement_score, ad_text,
user_in_train, ad_in_train` (see `SCHEMA.md`).

## Rules for the model owners
- `engagement_score` contains `clk`: use it as a target, never as an input.
- Save test predictions as `predictions/<variant>__seed<N>.csv` (`row_id,score`).
- Tune on val, report on test.

## Metrics (`evaluation/metrics.py`)
`evaluate()` ranks each user's logged impressions: AUC, LogLoss, NDCG@k, Recall@k, HitRate@k,
MAP@k, MRR. `evaluate_lists()` scores final ranked lists end to end (a click Stage 1 missed counts
as a miss); `coverage_gini()` measures marketplace exposure.

## Limitations to state in the report
- No timestamps in TaobaoAd_x1: test is day 8; validation is the last 10% of days 1-7 in file order.
- The btag code meanings in `config.py` are assumed.
- All IDs are anonymised, so `ad_text` carries no real-world meaning.
