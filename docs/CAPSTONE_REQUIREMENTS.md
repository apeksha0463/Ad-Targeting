# Ad Targeting Capstone Project: requirements checklist

Compiled from the Sprint 6 reference materials (Days 1–13 lectures and labs, Day 10 quiz,
sample AEC, Module 1–3 pre-reads, capstone starter notebook, presentation template).
Status: ✅ done · 🟡 partial · ❌ missing. Updated 2026-12-16 (Day 13), after the full-data run.

## Calendar and marks (40 marks)

| when | milestone | marks |
|---|---|---|
| Day 5 (Dec 4) | Architecture & scope sign-off charter | 2% |
| Day 11 (Dec 14) | Data synthesis & ingestion (OpenSearch + Neptune live) | 3% |
| Days 12–13 (Dec 15–16) | Candidate generation & ranking checkpoint | 3% |
| Day 15 (Dec 18) | Live defense on EC2: Multi-modal 8% · Algorithmic rigor & bias 8% · Architecture & trade-offs 8% · UI & explainability 8% | 32% |

Daily scorecard (Days 11–13): 5 pts live technical proof · 2 pts Git & PR hygiene (merged before 2 PM, ≥3 commits, 1 peer PR comment) · 3 pts oral "why".
Marks are moderated per student from commit history and Q&A.

## Day 11: data and ingestion

| requirement | status | note |
|---|---|---|
| SCHEMA.md, .gitignore, .env.example (placeholders only), requirements.txt | ✅ | |
| docs/day11_data_report.md: counts, join coverage %, seed | ✅ | full data |
| Sample by user, seed 42, full timelines kept | ✅ | team decision: 5% of all data (48,101 train users) instead of 5k–15k users |
| Chronological train/val/test, assert train.max < val.min < test.min | ✅ | event_idx proxy (no timestamps) |
| Cold-start cohorts isolated | ✅ | |
| OpenSearch: explicit knn_vector mapping before bulk load, `teamN_*` index | ✅ | `team1_ads` |
| Neptune `~id` prefix `T1_<ENTITY>_<ID>` on every vertex and edge | ✅ | |
| Never `g.V().drop()` on the shared cluster: drop only your own prefix | ✅ | `drop_team` + test |
| S3 staging prefix `s3://<bucket>/team1/` | ✅ | |
| Neptune is VPC-only: load and query from Workbench / in-VPC EC2 | ✅ | documented |
| Train-only edges, capped fan-out `.local(__.inE().limit(k))` | ✅ | |
| Live proof: OpenSearch `_count` + BM25+vector hit < 20 ms; Neptune V()/E() + 1 `.path()` | 🟡 | **AWS OpenSearch done** (team1_ads 257,671 docs, median 17.5 ms); **AWS Neptune loaded** from Workbench (`%load`), Stage-1 graph channels run on 500 users (scorecard §6); V()/E() + `.path()` screenshots from the notebook still to attach |
| TAU_CLIP = 0.0005 propensities | ✅ | |
| docs/day11_retro.md (4 prompts) | ✅ | |

## Day 12: Stage-1 retrieval and baselines

| requirement | status | note |
|---|---|---|
| OpenSearch BM25 + HNSW + RRF | ✅ | |
| Neptune 2-hop, supernode cap, provenance paths, cold-start net, train-only edges | ✅ | |
| Recall@100 script covering RRF **and Neptune** | ✅ | `retrieval/stage1.py` |
| Retrieval **p95 latency** | ✅ | 33.1 ms |
| Baseline ladder: MostPop → content TF-IDF → Cornac CF (ItemKNN/SVD), tuned on **validation** | ✅ | chronological split |
| Metrics: Recall@100 (stage 1), NDCG@10, MRR, Coverage & Gini | ✅ | |
| tests/: automated cold-start + latency assertions | ✅ | `tests/test_latency_coldstart.py` |
| docs/: baseline scorecard + retro notes | ✅ | `capstone_scorecard.md`, `day12_13_retro.md` |
| Never add raw BM25 to model scores | ✅ | RRF / min-max |

## Day 13: Stage-2 heavy ranking and hybrid

| requirement | status | note |
|---|---|---|
| Stage 2 ranks the **~100 Stage-1 candidates** down to top 10 | ✅ | ~158-ad pools |
| Heavy ranker beats Stage-1 precision baseline; log NDCG lift | ✅ | +26% NDCG@10 |
| Metrics: NDCG@10, MAP@10, HitRate@10 | ✅ | |
| Hybrid router (switching by history depth / weighted blend with per-user min-max, α_eff → 1 for cold) | ✅ | router + stacker |
| Never NaN scores or empty slates for new users/items | ✅ | tested |
| Negatives for Stage-2 training matched to the Stage-1 pool | ✅ | LambdaRank on val pools |
| End-to-end p95 latency profiled | ✅ | 48.0 ms (sum of stage p95s) |
| Exploration slot (1–2 slots) | ✅ | Thompson slot 4 |
| Side-by-side Day 12 retrieval vs Day 13 hybrid metrics | ✅ | scorecard |

## Topics taught and not yet used

| topic (day) | status |
|---|---|
| Implicit-feedback MF: **BPR / WMF** (Day 6: preferred for click data) | ✅ BPR |
| **Bandits**: ε-greedy / UCB1 / Thompson sampling (Day 5; reranking/ owner) | ✅ Thompson |
| Weighted hybrid with per-user min-max + cold-start fallback (Day 7) | ✅ |
| Residual "peeling" hybrid (Day 7, optional) | ➖ not done (optional) |
| Personalized PageRank / Adamic-Adar damping (Day 8, optional) | ➖ not done (optional); fan-out caps instead |
| Time-aware / recency decay (Day 9): no timestamps in TaobaoAd_x1, state as limitation | ➖ limitation stated |

## Day 15: app, serving and defense

| requirement | status |
|---|---|
| 3-stage funnel latency: Stage 1 < 40 ms, Stage 2 < 40 ms, Stage 3 < 20 ms; **p95 < 50 ms** target | ✅ 33.1 / 11.0 / 4.0 ms |
| Hard 20 ms timeouts on OpenSearch/Neptune; `degraded=True` fallback | 🟡 graph failures degrade to OpenSearch-only (counted); client timeout option in `hybrid.search` |
| `@st.cache_resource` for models and clients; `@st.cache_data` (TTL) for catalog; `st.session_state` for clicks | ✅ |
| 5–7 cards per view; 1-line "why"; details in an expander (progressive disclosure) | ✅ |
| Gremlin `.path()` explanations on cards | ✅ |
| Cold-start persona switch + "New user" badge (never claim history when empty) | ✅ |
| Evaluator mode (scores + ms timings), non-personalized toggle, "Clear my history" | ✅ |
| Slate health at top: ILD, categories covered, cold-start items surfaced, latency | ✅ |
| No raw scores shown to end users | ✅ (evaluator mode only) |
| Telemetry JSONL: impression_id, hashed user id, shown ids + ranks, model_version, is_warm, alpha_eff, latency_ms | ✅ |
| EC2: systemd `Restart=always`, 0.0.0.0:8501, `/_stcore/health`, swapfile; Streamlit Cloud backup | ✅ (`deploy/`; Streamlit Cloud uses `app/requirements.txt`) |
| Defense numbers: chronological NDCG@10, Coverage/Gini, p95 ms, telemetry | ✅ scorecard |
| 15-min presentation (template: 10 slides) + 8-min Q&A | ❌ |
