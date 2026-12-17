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
| BM25 | OpenSearch, user's top 10 categories + 5 brands vs `ad_text` | **0.1012** | 7.3* | 10.0* |
| Vector (HNSW) | user vector = mean embedding of the user's own training ads | 0.0100 | * | * |
| RRF | BM25 + 0.5 × vector (weight tuned on validation) | 0.0978 | * | * |
| Neptune 3-hop CF | user → ad ← peer → ad (30 user ads × 15 peers cap) | 0.0463 | 10.1 | 22.0 |
| Neptune cold start | user's top 10 categories → ≤ 5 new ads each | 0.0083 | 6.3 | 10.3 |
| **Pool → Stage 2** | RRF top 100 ∪ graph CF 50 ∪ graph cold 20 (~158 ads) | **0.1470** | **19.2** | **33.1** ✅ |

\* BM25 and vector run in one `msearch` request (OpenSearch server time p95 5 ms); OpenSearch and
Neptune run in parallel. 18.75% of the clicks on brand-new ads are in the pool; 0 users degraded.

**3-hop fix (Dec 16).** The first version of the 3-hop query restarted the walk with `.V(user)` after
`aggregate('seen')`, which runs once per ad already seen: a user with 300 ads became 300 copies, and the
"50 most-clicked ads" cap kept 50 copies of the same ad. Fixed with `sideEffect(out('impressed').aggregate('seen'))`.
Graph CF Recall@100 went 0.0074 → 0.0463 and the pool 0.1109 → 0.1470 (+33%). Caps were re-tuned on
latency (30 user ads × 15 peers, CF p95 22.0 ms; 50 × 25 gave 0.0566 but a 61 ms Stage-1 p95).

## 2. Stage 2: ranking the pool (`python -m models.stage2`)

| model | NDCG@10 | MAP@10 | HitRate@10 | Recall@10 | MRR | Coverage@10 | Gini@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| Stage-1 order (baseline) | 0.0261 | 0.0183 | 0.0609 | 0.0423 | 0.0266 | 0.1216 | 0.3054 | – | – |
| MostPop | 0.0075 | 0.0042 | 0.0233 | 0.0160 | 0.0061 | 0.0531 | 0.5336 | 0.1 | 0.2 ✅ |
| TF-IDF content | 0.0194 | 0.0130 | 0.0500 | 0.0339 | 0.0181 | 0.1154 | 0.3364 | 10.7 | 16.8 ✅ |
| ItemKNN | 0.0196 | 0.0136 | 0.0454 | 0.0329 | 0.0188 | 0.1066 | 0.3875 | 15.8 | 18.4 ✅ |
| UserKNN | 0.0192 | 0.0128 | 0.0468 | 0.0350 | 0.0173 | 0.0919 | 0.4682 | 16.1 | 19.1 ✅ |
| SVD | 0.0103 | 0.0065 | 0.0281 | 0.0199 | 0.0088 | 0.0650 | 0.5504 | 63.8 | 69.9 ❌ |
| BPR | 0.0167 | 0.0110 | 0.0410 | 0.0309 | 0.0145 | 0.0672 | 0.6292 | 19.4 | 28.6 ✅ |
| FM | 0.0093 | 0.0055 | 0.0273 | 0.0187 | 0.0081 | 0.0479 | 0.6186 | 87.4 | 114.2 ❌ |
| ColdStart | 0.0082 | 0.0048 | 0.0237 | 0.0169 | 0.0068 | 0.0493 | 0.5766 | 7.3 | 13.2 ✅ |
| Weighted router (TF-IDF ⊕ Stage 1, α tuned) | 0.0239 | 0.0164 | 0.0589 | 0.0392 | 0.0241 | 0.1209 | 0.3088 | – | – |
| LTR full (LightGBM, 8 ranker scores + features) | 0.0343 | 0.0232 | 0.0832 | 0.0591 | 0.0329 | 0.0794 | 0.5084 | 244.6 | 296.3 ❌ |
| LTR lean (MostPop, ItemKNN, BPR + features) | 0.0357 | 0.0249 | 0.0834 | 0.0575 | 0.0367 | 0.0811 | 0.5002 | 46.8 | 56.9 ❌ |
| **LTR serving (features only) — deployed** | **0.0379** | **0.0269** | **0.0872** | **0.0608** | **0.0380** | 0.0760 | 0.5266 | **10.0** | **10.9** ✅ |

† blending only, on top of precomputed ranker scores.

Findings
- Every base ranker alone scores **below** the Stage-1 order: they were trained on logged impressions
  (shown vs clicked), not on the Stage-1 pool (Day 13 "negative sampling bias").
- LightGBM LambdaRank trained on **validation Stage-1 pools** fixes this: **+45% NDCG@10, +43% HitRate@10,
  +43% MRR** over Stage 1 for the deployed model. On the larger pool the feature-only stacker is both the
  most accurate and the fastest: adding the base-ranker scores (lean / full) lowers NDCG and costs 5–27× the latency.
- Strongest features: the ad's training exposure, price, smoothed CTR, the Stage-1 rank, the share of the
  user's history in the ad's category.
- Cost: exposure concentrates (Gini@10 0.31 → 0.53, Coverage@10 0.12 → 0.08) → handled in Stage 3.

## 3. Stage 3: reranking (`python -m reranking.stage3_eval`)

| policy (on the deployed Stage-2 order) | NDCG@10 | HitRate@10 | Coverage@10 | Gini@10 | ILD | advertisers / list | new or rare ads | p95 ms |
|---|---|---|---|---|---|---|---|---|
| Stage 2 only | 0.0379 | 0.0872 | 0.0760 | 0.5266 | 0.67 | 8.17 | 24.3% | 2.6 |
| + Thompson exploration slot (slot 4) | 0.0364 | 0.0842 | 0.0833 | 0.4980 | 0.70 | 8.32 | 31.8% | 4.0 |
| IPS β 0.25 | 0.0335 | 0.0856 | 0.0793 | 0.4984 | 0.66 | 8.05 | 26.5% | 2.3 |
| MMR λ 0.7 | 0.0333 | 0.0733 | 0.0686 | 0.5595 | 0.86 | 9.20 | 20.9% | 13.6 |
| Advertiser cap 2 | 0.0365 | 0.0828 | 0.0748 | 0.5321 | 0.70 | 8.88 | 24.5% | 3.2 |
| Balanced (IPS + novelty + MMR + cap) | 0.0245 | 0.0540 | 0.0659 | 0.5739 | 0.90 | 9.64 | 20.1% | 11.5 |
| Balanced + exploration | 0.0243 | 0.0534 | 0.0756 | 0.5355 | 0.90 | 9.63 | 29.0% | 12.6 |

Default in the app: Stage 2 order + exploration slot (-3.8% NDCG for +9.5% coverage, -0.029 Gini and
+7.5 points of slots for new or rarely shown ads). MMR / caps are offered as presets.

## 4. End-to-end latency

| stage | p95 ms | budget |
|---|---|---|
| Stage 1 (OpenSearch ∥ Neptune) | 33.1 | 40 ✅ |
| Stage 2 (LightGBM serving ranker) | 10.95 | 40 ✅ |
| Stage 3 (default: exploration slot) | 3.99 | 20 ✅ |
| **Sum of p95s (upper bound on p95)** | **48.0** | 50 ✅ |

Measured inside the app (Streamlit, 35 requests: 25 existing + 10 new users; Stage 1 = lookup of the
precomputed pool, Stage 2 = live LightGBM, Stage 3 = reranking + Thompson slot), Dec 16 container:
p50 **40.3 ms**, p95 **52.6 ms** (stage p95s 16.0 / 19.0 / 20.5 ms), just over the 50 ms target and well
under the 100 ms hard limit. The same run on the pre-fix UI data gave p50 42.2 / p95 52.6 ms, so the
fix did not slow the app; the earlier 31.6 / 41.3 ms came from a faster container. The in-app time
includes Streamlit's own per-request overhead. Every slate's timings are in `logs/telemetry.jsonl`.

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

## 6. Live on AWS Neptune (team1 graph, ap-south-1, 2026-12-17)

Run from Neptune Workbench with `notebooks/03_neptune_workbench.ipynb`: the CSVs from
`retrieval.neptune_export` uploaded to `s3://<bucket>/team1/neptune/`, bulk-loaded with `%load`,
then the Stage-1 graph channels run for 500 test users with a click (same users and same
capped traversals on both sides).

| | real Neptune (Workbench) | local Gremlin stand-in |
|---|---|---|
| 3-hop CF Recall@50 | 0.0243 | 0.0512 |
| cold start Recall@20 | 0.0020 | 0.0080 |
| graph pool recall | 0.0263 | 0.0592 |
| graph pool size (mean) | 68.1 | 68.1 |
| CF p50 / p95 ms | 39.8 / 100.8 | 8.6 / 21.0 |
| cold start p50 / p95 ms | 18.0 / 35.6 | 6.6 / 11.9 |
| graph total p50 / p95 ms | 59.7 / **136.4** ❌ | 16.0 / 31.0 ✅ |

- **Same pool size, lower recall.** The traversals are capped with `limit()` (30 of the user's ads,
  15 peers per ad, 5 new ads per category). Which edges `limit()` keeps depends on each engine's
  storage order: TinkerGraph keeps file order, Neptune its own index order. So the two engines sample
  different peers and new ads, and on Neptune the sample hits fewer test clicks. Making the sample
  deterministic (e.g. ordering peers by clicks before the cap) would fix this, at some latency cost.
- **Latency over budget on Neptune** (Stage-1 budget 40 ms). Each traversal is a network round trip
  from the Workbench to a small, shared cluster that other teams use at the same time, and the first
  pass runs on a cold cache. The local figures have no network and no other users.

## 7. Data and bias (train split)

48,101 users · 226,537 ads · 980,757 impressions · CTR 5.21%. Exposure Gini 0.626 (ads),
0.730 (advertisers); top 1% of ads get 21.8% of impressions; 47.2% of ads shown once
→ propensities clipped at TAU = 0.0005 (max IPS weight 2,000).
