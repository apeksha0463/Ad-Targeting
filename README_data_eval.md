# data_pipeline/ and evaluation/

Run from the project root (needs about 10 GB free disk to be safe):

    pip install -r requirements.txt
    python -m data_pipeline.download
    python -m data_pipeline.prepare --fraction 0.05
    python -m evaluation.ablation --baseline full

## Output (data/processed/{train,valid,test}.parquet)
Original columns, with histories parsed to integer lists (not padded), plus
`row_id, hist_len, cate_affinity, brand_affinity, engagement_score, ad_text`.

## Rules for the model owners
- `engagement_score` contains `clk`: use it as a target, never as an input.
- Save test predictions as `predictions/<variant>__seed<N>.csv` (`row_id,score`).
- Tune on valid, report on test.

## Limitations to state in the report
- No timestamps in TaobaoAd_x1: test is day 8, but valid is a random 10% of days 1-7.
- The btag code meanings in `config.py` are assumed.
- All IDs are anonymised, so `ad_text` carries no real-world meaning.
- Ranking metrics rank each user's logged impressions, not the whole ad catalogue.
  These lists are often short, so Recall@10 can look very high.
