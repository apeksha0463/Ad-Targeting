# Ad Targeting Capstone Project

Sprint 6 Recommender Systems capstone (Team 1). A 3-stage ad recommender on the Alibaba
**TaobaoAd_x1** click log: Amazon OpenSearch + Amazon Neptune retrieval → LightGBM ranking →
fairness-aware reranking, served by a Streamlit app on EC2.

| member | module | responsibilities |
|---|---|---|
| Atif | `data_pipeline/`, `evaluation/` | download, user sampling, history parsing, engagement score, ad text, chronological split, metrics |
| Apeksha | `retrieval/`, `deploy/` | OpenSearch `team1_*` BM25 + vector + RRF, Neptune graph, candidate recall, EC2 |
| Mayur | `models/` | Cornac baselines (MostPop, KNN, SVD, BPR, FM), cold start, Stage-2 ranker, checkpoints, tests |
| Mohith | `reranking/`, `app/` | IPS, MMR, advertiser caps, novelty, exploration slot, trade-offs, Streamlit UI, explanations, telemetry |

## Architecture

```
 257,671 ads ──► Stage 1 (p95 33 ms) ──────────────► Stage 2 (p95 11 ms) ───► Stage 3 (p95 4 ms)  ──► 7-10 cards
                 OpenSearch team1_ads                 LightGBM LambdaRank        IPS · MMR · caps
                 BM25 + HNSW vector (weighted RRF)    trained on Stage-1 pools   Thompson exploration slot
                 ∥ Neptune T1_* graph                 cold users / ads handled   explanations + telemetry
                 3-hop CF + cold-start via category   by the same model
                 → ~158 candidates (Recall@100 0.147)
```

## Results (test = day 8, 4,982 users with a click; full tables in `docs/capstone_scorecard.md`)

| | metric | value |
|---|---|---|
| Stage 1 | Recall@100 of the candidate pool | **0.147** (random: 0.0004) |
| Stage 2 | NDCG@10 / HitRate@10 / MRR vs Stage-1 order | **0.0379 / 0.0872 / 0.0380** (+45% / +43% / +43%) |
| Stage 3 | exploration slot: Coverage@10, Gini@10 | 0.076 → 0.083, 0.527 → 0.498 (−4.0% NDCG) |
| Serving | end-to-end p95 (sum of stage p95s) | **48.0 ms** (budget 50 ms) |

## Quick start

```
pip install -r requirements.txt -r requirements_models.txt
docker compose up -d                 # local OpenSearch + Gremlin (or fill .env for AWS)
python run_capstone.py               # data -> ingest -> Stage 1 -> Stage 2 -> Stage 3 -> tests
streamlit run app/streamlit_app.py   # or run_app.bat / ./run_app.sh
```

Step-by-step instructions: `HOWTO.md`. AWS settings: copy `.env.example` to `.env` and replace
the `REPLACE_WITH_...` values (`retrieval/README.md`).

## Data

5% of all data, sampled by user (seed 42) so every user's history stays complete: 1,244,320 of
25,029,426 impressions. Train 980,757 · val 108,973 · test 153,666 rows; 18.5% of test rows are
ads never seen in training. Details: `docs/day11_data_report.md`, schema: `SCHEMA.md`.

## Rules
- `clk` and `engagement_score` are targets only, never model inputs.
- Tune on validation only; test is scored once per final run.
- No secrets in Git (`.env` is ignored; `tests/test_no_secrets.py`).
- Shared AWS namespaces: OpenSearch `team1_*`, Neptune `T1_<ENTITY>_<ID>`, S3 `team1/`; never drop
  another team's data.

## Documents
| file | content |
|---|---|
| `docs/CAPSTONE_LOG.md` | what was done, step by step, and why |
| `docs/capstone_scorecard.md` | performance and latency of every model in every stage |
| `docs/CAPSTONE_REQUIREMENTS.md` | course requirements checklist |
| `docs/PROJECT_STATUS.md` | per-member status |
| `docs/day11_data_report.md`, `docs/day11_retro.md`, `docs/day12_13_retro.md` | daily deliverables |
| `reports/` | generated result tables (Stage 1, 2, 3, per-model, EDA) |
| `notebooks/` | executed walkthroughs (01, 02); `03_neptune_workbench.ipynb` to run in AWS Neptune Workbench |
