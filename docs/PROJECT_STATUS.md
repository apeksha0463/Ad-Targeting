# Project status by team member

Checked against the team plan (section 9, module assignments). "Proof" is a command
that passes, or an output file in the repo. All tests: `pytest tests/` gives **62 passed**
(the live OpenSearch/Gremlin tests need `RUN_LIVE_RETRIEVAL=1` and `docker compose up -d`).

## Repository structure (planned vs present)

| folder | status |
|---|---|
| `data_pipeline/` | present |
| `retrieval/` | present |
| `models/` | present |
| `reranking/` | present |
| `app/` | present |
| `notebooks/` | present: `01_end_to_end_walkthrough.ipynb`, `02_opensearch_neptune_integration.ipynb` (both executed, 0 errors) |
| `evaluation/` | present |
| extra | `deploy/` (EC2), `docs/`, `reports/`, `tests/`, `ui_data/` |

## Atif: `data_pipeline/` and `evaluation/` (Multi-Modal Integration)

| responsibility | status | proof |
|---|---|---|
| Download + extract TaobaoAd_x1 (MD5 checked) | done | `data_pipeline/download.py` |
| Random user sampling (5%, seed 42) | done | `prepare.keep_user`; 981,915 / 108,743 / 153,900 rows (README_models.md) |
| Parse behaviour history sequences | done | `features.parse_histories` |
| Fused engagement score | done | `features.add_engagement_score` (target only) |
| Synthesized ad text | done | `features.add_ad_text` |
| Chronological split | done (Day 11) | `split.py`, `verify_day11.py` (21 checks), `tests/test_day11_pipeline.py` |
| Multi-modal fusion (profile + sequence + text + vector) | done (Day 11) | `fusion.py`, join coverage in `docs/day11_data_report.md` |
| Evaluation metrics | done | `evaluation/metrics.py` (AUC, GAUC, LogLoss, NDCG, Recall, MRR) |
| Ablation tables | **partial** | `evaluation/results/ablation.md` has only the baseline row. Model variants are compared in `reports/model_results.md`; rerun `python -m evaluation.ablation` after `models.run_all` to fill it |
| Data report with real chronological counts | **pending: needs the data** | run `python -m data_pipeline.build_day11` |

## Apeksha: `retrieval/` and AWS deployment (Data Synthesis, Architecture)

| responsibility | status | proof |
|---|---|---|
| OpenSearch indexing under `team1_*` | done | default index `team1_ads`; `ingest_opensearch.py` |
| Hybrid BM25 + vector retrieval | done | `opensearch_mapping.json` (BM25 + 64-d HNSW); `verify_opensearch.py`: probe ad is top hit, median 6 ms (local) |
| RRF | done | `hybrid.py` (client-side RRF, k = 60) + tests |
| Candidate recall evaluation | done (subset) | `reports/candidate_recall.md`: 66 real users, Recall@100 BM25 0.351, RRF 0.357, kNN 0.158, random 0.032. Full-data run: `python -m retrieval.candidates` |
| Neptune graph ingestion | done (local) | train-only CSVs + loader, cold-start ads as metadata-only vertices; V/E counts, 1 `.path()`, 0 leaked users, 0 impressed edges on cold ads (Gremlin Server 3.7.2) |
| Gremlin candidate generation (Day 8 lab) | done (local) | `retrieval/graph_recs.py`: 2-hop lookalikes, 3-hop CF with fan-out cap, cold-start rescue via category with `.path()`; `test_live_graph_recs` |
| OpenSearch + Neptune in the app | done | **Live retrieval** tab: BM25 / k-NN / RRF and graph candidates; clear message when not configured or unreachable |
| AWS connection placeholders | done | `.env.example` (`REPLACE_WITH_...`), `OPENSEARCH_MODE` / `NEPTUNE_MODE` = `aws` or `local`; `notebooks/02_opensearch_neptune_integration.ipynb` |
| EC2 setup and deployment | done (tested in container) | `deploy/ec2_user_data.sh` + systemd unit; tested on Ubuntu 24.04: app healthy, HTTP 200 |
| Live AWS OpenSearch / Neptune / EC2 | **not verified** | needs the team's AWS account; fill `.env` and rerun the verify scripts |

## Mayur: `models/` (Algorithmic Rigor, Checkpoint)

| responsibility | status | proof |
|---|---|---|
| Cornac baselines: MostPop, ItemKNN, UserKNN, SVD | done | `models/baselines.py`, `models/cf.py`; 3-seed table in `reports/model_results.md` |
| FM | done | `models/fm.py`; best GAUC 0.5374 (+0.0172 over baseline) |
| Cold-start for new ads and users | done | `models/coldstart.py`; subset table in `reports/model_results.md` |
| Cornac `BaseMethod.from_splits` + cold item map test | done (Day 11) | `models/cornac_data.py`, `tests/test_cornac_coldstart.py` |
| MostPop val baseline logged | **pending: needs the data** | `python -m models.mostpop_smoke` writes `reports/day11_mostpop_val.json` |
| Ranking evaluation | done | AUC/GAUC/NDCG/Recall/HitRate/MRR across seeds 42-44 |
| Checkpoints | done | `models/checkpoints/` (FM, MostPop, TF-IDF); reloaded and scored on the UI subset: FM AUC 0.597, GAUC 0.546 |
| Unit tests | done | `tests/test_models.py`: 7 passed |

## Mohith: `reranking/` and `app/` (UI, bias)

| responsibility | status | proof |
|---|---|---|
| IPS with clipping | done | `bias_audit.py` (TAU 0.0005, 108,824 ads clipped), `policies.ips` |
| MMR | done | `policies.mmr` |
| Advertiser caps | done | `policies.apply_cap` (cap 1 gives max 1 ad per advertiser) |
| Novelty scoring | done | `policies.novelty` (-log2 exposure share, 0-1) |
| Trade-off analysis | done | `reranking/tradeoff.md` / `.png`: 90 real users, 9 policies; MMR λ 0.5 raises ILD 0.772 to 0.840 and NDCG 0.281 to 0.295; IPS β 0.5 raises tail share 0.22 to 0.49 at -0.076 NDCG |
| Streamlit UI | done | `app/streamlit_app.py`: 4 tabs, 5 presets, first load ~3 s, preset switch ~80 ms |
| Explanations | done | `reranking/explain.py`: history match, train CTR, cold ad, rank change |
| Feedback and exposure logging | done | `logs/feedback.jsonl`, `logs/exposure.jsonl`; tested by `test_app_feedback_writes_log` |

## What only the team can still do

1. Run `python run_day11.py` on a machine with the data (fills the data report and the MostPop val log).
2. Run `python -m evaluation.ablation --baseline full` after `models.run_all` to fill the ablation table.
3. Point `.env` at the team's AWS OpenSearch/Neptune, run `retrieval.verify_opensearch` / `verify_neptune`, and launch EC2 with `deploy/ec2_user_data.sh`.
