# Ad Targeting Capstone Project: status by team member

Checked against the team plan and the Sprint 6 reference materials (`docs/CAPSTONE_REQUIREMENTS.md`).
All results are on the full capstone data (5% of TaobaoAd_x1, sampled by user, seed 42); numbers in
`docs/capstone_scorecard.md`. Tests: `pytest tests/` (live retrieval checks with `RUN_LIVE_RETRIEVAL=1`).

## Atif: `data_pipeline/` and `evaluation/` (Multi-Modal Integration 8%)

| responsibility | status | proof |
|---|---|---|
| Download + extract TaobaoAd_x1 (MD5 checked) | ✅ | `data_pipeline/download.py`: train.csv / test.csv OK |
| User sampling, 5% of all data, seed 42, full histories kept | ✅ | 1,244,320 of 25,029,426 rows (4.97%) |
| Reproducible cleaning | ✅ | `clean.py`: 0 null IDs, 1,162 duplicates removed |
| Behaviour history parsing, engagement score, synthesized ad text | ✅ | `features.py` |
| Multi-modal fusion (profile + sequence + text + 64-d vector) | ✅ | `fusion.py`, join coverage in `docs/day11_data_report.md` |
| Chronological train / val / test + cold-start isolation | ✅ | `verify_day11.py` 21/21 on real data |
| Evaluation metrics (no GAUC) | ✅ | `evaluation/metrics.py`: AUC, NDCG@k, MAP@k, HitRate@k, Recall@k, MRR, end-to-end list metrics, Coverage, Gini |
| EDA on capstone data | ✅ | `reports/eda/eda_summary.md` |
| Ablation table | ✅ | `evaluation/results/ablation.md` (from `models.run_all` predictions) |

## Apeksha: `retrieval/` and AWS deployment (Data Synthesis 3%, Architecture 8%)

| responsibility | status | proof |
|---|---|---|
| OpenSearch `team1_ads`: BM25 + HNSW vector, explicit mapping | ✅ | 257,671 ads, 0 errors; `verify_opensearch` PASS |
| Hybrid retrieval with weighted RRF (tuned on validation) | ✅ | `hybrid.py`; one `msearch` for BM25 + k-NN |
| Neptune graph, Day 11 namespace rules (`T1_*` ids, `team` property, scoped drop, S3 `team1/`) | ✅ | 489,075 V / 1,580,718 E; `verify_neptune` PASS; `test_live_drop_is_scoped_to_team` |
| Gremlin candidates with supernode caps (3-hop CF, cold-start via category, `.path()`) | ✅ | `graph_recs.py`, p95 ≈ 10–28 ms |
| Candidate recall evaluation | ✅ | Stage-1 pool Recall@100 = 0.147; p95 33.1 ms (`reports/stage1_test.json`) |
| EC2 deployment | ✅ (container-tested) | `deploy/ec2_user_data.sh`, systemd unit |
| Live AWS OpenSearch / Neptune / EC2 | ⏳ team | fill `.env` (placeholders), run `run_capstone.py --neptune-load bulk` from EC2 |

## Mayur: `models/` (Algorithmic Rigor 8%, Checkpoint 3%)

| responsibility | status | proof |
|---|---|---|
| Cornac baselines: MostPop, ItemKNN, UserKNN, SVD + **BPR** (implicit), FM | ✅ | `baselines.py`, `cf.py`, `fm.py`; 3-seed table `reports/model_results.md` |
| Cornac `BaseMethod.from_splits` + cold-item `iid_map` test; MostPop val baseline | ✅ | `cornac_data.py`, `tests/test_cornac_coldstart.py`, `reports/day11_mostpop_val.json` |
| Cold-start handling for new ads and users | ✅ | `coldstart.py`; Stage-2 ranker scores every new user / ad (no NaN, full slates: `tests/test_latency_coldstart.py`) |
| Stage-2 heavy ranker beating Stage 1 | ✅ | LightGBM LambdaRank on Stage-1 pools: NDCG@10 0.0261 → 0.0379 (+45%), p95 11.0 ms (`models/ltr.py`, `reports/stage2_results.md`) |
| Hybrid router | ✅ | weighted α-router (baseline) + stacker; cold users / ads routed |
| Checkpoints, unit tests | ✅ | `models/checkpoints/`, `tests/test_models.py`, serving model `ui_data/ltr_serving.txt` |

## Mohith: `reranking/` and `app/` (Bias 8%, Trade-offs 8%, UI 8%)

| responsibility | status | proof |
|---|---|---|
| Exposure / Gini bias audit, IPS with clipped propensities (TAU 0.0005) | ✅ | `bias_audit.md`: Gini 0.626, 47.2% of ads clipped |
| MMR, advertiser caps, novelty | ✅ | `policies.py` |
| Bandit exploration slot (Thompson sampling) | ✅ | `bandit.py`: +9.6% coverage, −0.029 Gini for −4.0% NDCG |
| Trade-off analysis on full test set | ✅ | `reports/stage3_results.md` (4,978 users, 7 policies, latency) |
| Streamlit UI on the 3-stage funnel with live Stage 2 + 3 | ✅ | `app/streamlit_app.py`: personas, cold-start badge, non-personalised mode, evaluator mode, clear-history |
| Explanations (history match, CTR, graph `.path()`) | ✅ | card reason + "Why this ad?" drawer |
| Telemetry and feedback JSONL | ✅ | `logs/telemetry.jsonl` (impression id, hashed user, model version, is_warm, alpha_eff, latency), `logs/feedback.jsonl` |

## Still to do by the team
1. Fill `.env` with the AWS OpenSearch / Neptune / S3 values and run the pipeline from the in-VPC EC2.
2. Day 15 presentation (template: 10 slides, 15 min + 8 min Q&A) from `docs/capstone_scorecard.md`.
