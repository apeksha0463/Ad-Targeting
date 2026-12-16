# Ad Targeting Capstone Project: performance and latency scorecard

All numbers: 5% user sample of TaobaoAd_x1 (seed 42), chronological split, **test = day 8,
4,982 users with at least one click** (4,978 with a non-empty pool). End-to-end: a click
that Stage 1 never retrieved counts as a miss in every Stage-2/3 metric. Tuning used
validation only. Latency measured on 4 vCPU with local Docker stand-ins (OpenSearch 2.17.1,
Gremlin Server 3.7.2) and includes the Python client round trip.

Budgets (Day 10 lecture / sample AEC): Stage 1 < 40 ms, Stage 2 < 40 ms, Stage 3 < 20 ms,
end-to-end p95 < 50 ms (< 100 ms hard limit).

## 1. Stage 1: candidate retrieval (`python -m retrieval.stage1 --split test`)

Catalog: 257,671 ads (226,537 seen in train + 31,134 new). Random retrieval: Recall@100 = 0.0004.

| channel | what it is | Recall@100 | p50 ms | p95 ms |
|---|---|---|---|---|
| BM25 | OpenSearch, user's top 10 categories + 5 brands vs `ad_text` | **0.1012** | 6.9* | 10.7* |
| Vector (HNSW) | user vector = mean embedding of the user's own training ads | 0.0100 | * | * |
| RRF | BM25 + 0.5 × vector (weight tuned on validation) | 0.0978 | * | * |
| Neptune 3-hop CF | user → ad ← peer → ad (50 user ads × 25 peers cap) | 0.0074 | 5.2 | 27.9 |
| Neptune cold start | user's top 10 categories → ≤ 5 new ads each | 0.0083 | 6.0 | 10.0 |
| **Pool → Stage 2** | RRF top 100 ∪ graph CF 50 ∪ graph cold 20 (~135 ads) | **0.1109** | **13.8** | **38.3** ✅ |

\* BM25 and vector run in one `msearch` request (OpenSearch server time p95 6 ms); OpenSearch and
Neptune run in parallel. 18.75% of the clicks on brand-new ads are in the pool; 0 users degraded.

## 2. Stage 2: ranking the pool (`python -m models.stage2`)

| model | NDCG@10 | MAP@10 | HitRate@10 | Recall@10 | MRR | Coverage@10 | Gini@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| Stage-1 order (baseline) | 0.0261 | 0.0183 | 0.0609 | 0.0423 | 0.0266 | 0.1216 | 0.3054 | – | – |
| MostPop | 0.0081 | 0.0045 | 0.0269 | 0.0177 | 0.0065 | 0.0613 | 0.5071 | 0.1 | 0.2 |
| TF-IDF content | 0.0193 | 0.0129 | 0.0496 | 0.0338 | 0.0178 | 0.1152 | 0.3372 | 8.1 | 10.5 |
| ItemKNN | 0.0217 | 0.0147 | 0.0528 | 0.0369 | 0.0215 | 0.1218 | 0.3032 | 13.4 | 14.9 |
| UserKNN | 0.0215 | 0.0145 | 0.0536 | 0.0368 | 0.0209 | 0.1167 | 0.3266 | 12.9 | 14.6 |
| SVD | 0.0113 | 0.0068 | 0.0327 | 0.0222 | 0.0096 | 0.0810 | 0.4750 | 57.9 | 60.1 |
| BPR | 0.0200 | 0.0133 | 0.0504 | 0.0348 | 0.0190 | 0.0939 | 0.4413 | 18.8 | 19.5 |
| FM | 0.0096 | 0.0059 | 0.0275 | 0.0183 | 0.0088 | 0.0644 | 0.5082 | 89.9 | 93.4 |
| ColdStart | 0.0086 | 0.0051 | 0.0257 | 0.0175 | 0.0073 | 0.0584 | 0.5184 | 7.7 | 13.8 |
| Weighted router (TF-IDF ⊕ Stage 1, α tuned) | 0.0239 | 0.0164 | 0.0589 | 0.0390 | 0.0242 | 0.1209 | 0.3083 | 2.0† | 2.2† |
| LTR full (LightGBM, 8 ranker scores + features) | **0.0339** | **0.0236** | **0.0791** | **0.0554** | 0.0341 | 0.0949 | 0.4260 | 238.7 | 254.8 ❌ |
| LTR lean (MostPop, ItemKNN, BPR + features) | 0.0336 | 0.0235 | 0.0783 | 0.0537 | **0.0350** | 0.0907 | 0.4374 | 44.6 | 48.5 ❌ |
| **LTR serving (features only) — deployed** | 0.0328 | 0.0224 | 0.0787 | 0.0545 | 0.0332 | 0.0926 | 0.4268 | **6.9** | **7.5** ✅ |

† blending only, on top of precomputed ranker scores.

Findings
- Every base ranker alone scores **below** the Stage-1 order: they were trained on logged impressions
  (shown vs clicked), not on the Stage-1 pool (Day 13 "negative sampling bias").
- LightGBM LambdaRank trained on **validation Stage-1 pools** fixes this: **+26% NDCG@10, +29% HitRate@10,
  +25% MRR** over Stage 1 for the deployed model; the full stack adds only +3% NDCG more at 34× the latency.
- Strongest features: how often the ad's category appears in the user's history, the ad's training
  exposure and CTR, the Stage-1 rank.
- Cost: exposure concentrates (Gini@10 0.31 → 0.43, Coverage@10 0.12 → 0.09) → handled in Stage 3.

## 3. Stage 3: reranking (`python -m reranking.stage3_eval`)

| policy (on the deployed Stage-2 order) | NDCG@10 | HitRate@10 | Coverage@10 | Gini@10 | ILD | advertisers / list | new or rare ads | p95 ms |
|---|---|---|---|---|---|---|---|---|
| Stage 2 only | **0.0328** | **0.0787** | 0.0926 | 0.4268 | 0.61 | 7.60 | 36.6% | 1.9 |
| + Thompson exploration slot (slot 4) | 0.0313 | 0.0753 | **0.0977** | **0.4099** | 0.64 | 7.82 | **42.6%** | 2.8 |
| IPS β 0.25 | 0.0289 | 0.0725 | 0.0950 | 0.4106 | 0.61 | 7.65 | 41.2% | 1.9 |
| MMR λ 0.7 | 0.0304 | 0.0743 | 0.0887 | 0.4485 | 0.78 | 8.51 | 35.4% | 7.6 |
| Advertiser cap 2 | 0.0308 | 0.0717 | 0.0917 | 0.4330 | 0.64 | 8.61 | 38.1% | 2.0 |
| Balanced (IPS + novelty + MMR + cap) | 0.0249 | 0.0613 | 0.0887 | 0.4444 | **0.84** | **9.27** | 38.3% | 7.7 |
| Balanced + exploration | 0.0238 | 0.0589 | 0.0941 | 0.4280 | 0.85 | 9.29 | 45.3% | 8.0 |

Default in the app: Stage 2 order + exploration slot (−4.6% NDCG for +5.5% coverage, −0.017 Gini and
+6 points of slots for new or rarely shown ads). MMR / caps are offered as presets.

## 4. End-to-end latency

| stage | p95 ms | budget |
|---|---|---|
| Stage 1 (OpenSearch ∥ Neptune) | 38.3 | 40 ✅ |
| Stage 2 (LightGBM serving ranker) | 7.5 | 40 ✅ |
| Stage 3 (default: exploration slot) | 2.8 | 20 ✅ |
| **Sum of p95s (upper bound on p95)** | **48.6** | 50 ✅ |

Measured inside the app (Streamlit, 35 requests: 25 existing + 10 new users; Stage 1 = lookup of the
precomputed pool, Stage 2 = live LightGBM, Stage 3 = reranking + Thompson slot): p50 **31.6 ms**,
p95 **41.3 ms** (stage p95s 12.3 / 11.2 / 18.0 ms). Every slate's timings are in `logs/telemetry.jsonl`.

`tests/test_latency_coldstart.py` asserts the Stage 2 and Stage 3 budgets on every run and the
Stage 1 budget against live services (`RUN_LIVE_RETRIEVAL=1`).

## 5. Live on AWS OpenSearch (team1_ads, ap-south-1, 2026-12-16)

`python -m retrieval.ingest_opensearch --recreate --include-cold`: 257,671 ads indexed, 0 errors (3 min 28 s).
`python -m retrieval.verify_opensearch`: PASS `_count` 257,671 · hybrid hits · probe ad top hit ·
median took **17.5 ms** (< 20 ms).

Stage 1 OpenSearch channels on 1,000 test users (`reports/stage1_test_aws_opensearch.json`):

| | Recall@100 | server `took` p50 / p95 |
|---|---|---|
| BM25 | 0.0919 | |
| weighted RRF (BM25 + vector) | 0.0864 | 12 / 36 ms (both queries, one `msearch`) |

The client round trip from the build machine (outside India) was p50 265 ms: network distance to
Mumbai. On the in-VPC EC2 in ap-south-1 the round trip is close to the server time.
Neptune is VPC-only: load it from Workbench (`docs/AWS_OpenSearch_Neptune_Setup_Guide.pdf`).

## 6. Data and bias (train split)

48,101 users · 226,537 ads · 980,757 impressions · CTR 5.21%. Exposure Gini 0.626 (ads),
0.730 (advertisers); top 1% of ads get 21.8% of impressions; 47.2% of ads shown once
→ propensities clipped at TAU = 0.0005 (max IPS weight 2,000).
