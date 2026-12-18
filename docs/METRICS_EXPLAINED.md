# Ad Targeting Capstone Project: every metric explained

What each metric means, our actual value, whether that value is good, and how it could be raised.
All values: test day 8, 4,978 users with a click (end to end: a click Stage 1 never retrieved
counts as a miss), from `reports/` and `docs/capstone_scorecard.md`.

---

## 0. The one thing to understand first: why our numbers look "small"

Ranking metrics are only big when the task is easy. Ours is hard:

- **257,671 ads**, and a user clicks on average **1.59 ads** on the test day.
- We predict **tomorrow** (day 8) from the past (days 1–7), not a random holdout.
- **Stage 1 finds 14.7% of the clicks** (Recall@100 of the pool). The other 85.3% can never
  appear in the top 10, so every later metric has a hard ceiling.

So judge each value against two reference points, measured on the same pools:

| reference | NDCG@10 | HitRate@10 | MRR |
|---|---|---|---|
| random order of each user's pool | 0.0039 | 0.0127 | 0.0034 |
| **our deployed model** | **0.0379** | **0.0872** | **0.0380** |
| perfect order of each user's pool (ceiling) | 0.1577 | 0.1967 | 0.1967 |

**Reading:** we are about **10× better than random** and reach **24% of the best score possible**
with our candidate pools. To go much higher, Stage 1 must find more of the clicked ads first.

The same models on the *easy* task (rank only the ~8 ads each user was actually shown) score
NDCG@10 ≈ 0.54 (FM 0.5502): there are only 8 candidates and at least one is the click.
That is why a 0.0379 here and a 0.55 there are both correct.

---

## 1. Stage 1: retrieval metrics

### Recall@100
**What it is:** of the ads a user actually clicked on day 8, the share found among the retrieved candidates.
**Range:** 0 to 1, higher is better. Random 100 ads out of 257,671: **0.0004**.

| channel | our value | is it good? |
|---|---|---|
| BM25 (keyword search, OpenSearch) | 0.1012 | good: 250× random |
| Vector (HNSW kNN) | 0.0100 | weak |
| RRF (BM25 + 0.5 × vector) | 0.0978 | same as BM25 (vector adds little) |
| Neptune 3-hop CF | 0.0463 | useful: finds ads text search cannot |
| Neptune cold start | 0.0083 | small but targets brand-new ads |
| **Pool (union, ~158 ads)** | **0.1470** | **best: the channels complement each other** |

Validation: pool 0.1246. Real AWS OpenSearch on 1,000 users: BM25 0.0919, RRF 0.0864.
Real AWS Neptune on 500 users: graph pool 0.0263 (local copy, same users: 0.0592).

**Why the vector channel is weak:** the dataset has no real ad text; `ad_text` is built from IDs,
so the 64-d vectors mostly repeat the category that BM25 already uses.

**How to raise it:**

- Real ad titles / images → real text and image embeddings (biggest gain for the vector channel).
- More candidates (depth 200 instead of 100): more recall, more Stage-2 latency.
- Order graph peers by clicks before `limit()` so Neptune samples the strongest neighbours.
- Add channels: "trending in the user's categories", co-click item-to-item lists.
- Tune per-channel weights on validation (we already tuned the vector weight 0.5 and 10 categories + 5 brands).

### Cold-ad recall in the pool: **18.75%**
Share of clicks on brand-new ads (never shown in training) that the pool contains.
Good for ads with zero history. Raise it with richer new-ad content and more cold-start slots per category.

### Pool size: **~158 ads per user**
Not good or bad by itself: bigger pools raise recall but cost Stage-2 time.

---

## 2. Stage 2 / Stage 3: ranking metrics (top 10)

All computed on the final top-10 list per user. Missed clicks count as misses.

### NDCG@10 — the main decision metric
**What it is:** rewards putting clicked ads near the top. A click at rank 1 counts fully; at rank 10 about 0.29 as much.
Normalised so 1.0 = every click at the top of the list.
**Our value: 0.0379** (Stage-1 order 0.0261 → **+45%**). Random 0.0039, ceiling 0.1577.
**Is it good?** Yes for this setup: 10× random, 24% of the ceiling. Small in absolute terms because of the ceiling above.
**How to raise it:**

1. Raise Stage-1 recall (lifts the ceiling — the biggest lever).
2. Better features for LightGBM: recency of the user's category interest, time of day, price
   preference vs ad price, ad CTR within the user's segment.
3. More training data: run on 100% of users instead of 5%.
4. Real ad content (titles, images).
5. Tune LambdaRank (trees, learning rate, `lambdarank_truncation_level`) on validation.

### HitRate@10
**What it is:** share of users with at least one clicked ad in their top 10.
**Our value: 0.0872** (8.7% of users; Stage-1 order 0.0609 → **+43%**). Ceiling 0.1967, random 0.0127.
**Read as:** about 1 in 11 users sees an ad they will click. Raise it the same way as NDCG.

### MRR (Mean Reciprocal Rank)
**What it is:** 1 / rank of the first clicked ad (rank 1 → 1.0, rank 4 → 0.25, not in the list → 0).
**Our value: 0.0380** (+43%). Ceiling 0.1967.
**Raise it:** better top-1 ordering; MRR rewards getting the very first slot right.

### MAP@10 (Mean Average Precision)
**What it is:** precision at each rank where a click appears, averaged; rewards several clicks ranked high.
**Our value: 0.0269** (Stage-1 order 0.0183). Ceiling 0.1472.

### Recall@10
**What it is:** share of a user's clicks that appear in the top 10.
**Our value: 0.0608** (Stage-1 order 0.0423). Ceiling 0.1471 (= the pool's recall).

### Coverage@10 (catalog coverage)
**What it is:** share of the catalog shown in anyone's top 10.
**Our value: 0.0760** after Stage 2 → **0.0833** with the exploration slot (+9.6%).
Stage-1 order: 0.1216.
**Is it good?** Higher = more ads get a chance. Ranking for accuracy lowers it (the model prefers proven ads).
**Raise it:** exploration slot (default), IPS, novelty boost, advertiser caps.

### Gini@10 (exposure inequality of the top-10 lists)
**What it is:** 0 = every shown ad gets equal exposure, 1 = one ad gets everything. **Lower is fairer.**
**Our value: 0.5266** after Stage 2 → **0.4980** with the exploration slot. Stage-1 order: 0.3054.
**Raise fairness (lower Gini):** exploration slot, IPS (β), advertiser cap, novelty (γ).

### ILD (intra-list diversity)
**What it is:** how different the ads in one list are (category, brand, price tier); 0 = all alike, 1 = all different.
**Our value: 0.67** (Stage 2) → 0.70 (exploration) → 0.86 (MMR λ 0.7) → 0.90 (Balanced).
**Raise it:** MMR (lower λ = more variety), at some NDCG cost.

### Advertisers per list
Distinct advertisers in a 10-ad list: **8.17** (Stage 2) → 8.88 (cap 2) → 9.64 (Balanced). Raise with the advertiser cap.

### New / rare ad share
Share of slots given to new ads or ads at the propensity floor: **24.3% → 31.8%** with the exploration slot.

### The trade-off in one line
Default (exploration slot): **−4.0% NDCG@10** for **+9.6% Coverage@10**, Gini 0.527 → 0.498 and
**+7.5 points** more slots for new or rare ads. MMR / caps / Balanced buy more diversity at more NDCG cost:

| policy | NDCG@10 | Coverage@10 | Gini@10 | ILD | new/rare ads |
|---|---|---|---|---|---|
| Stage 2 only | 0.0379 | 0.0760 | 0.527 | 0.67 | 24.3% |
| + exploration slot (default) | 0.0364 | 0.0833 | 0.498 | 0.70 | 31.8% |
| IPS β 0.25 | 0.0335 | 0.0793 | 0.498 | 0.66 | 26.5% |
| MMR λ 0.7 | 0.0333 | 0.0686 | 0.560 | 0.86 | 20.9% |
| Advertiser cap 2 | 0.0365 | 0.0748 | 0.532 | 0.70 | 24.5% |
| Balanced | 0.0245 | 0.0659 | 0.574 | 0.90 | 20.1% |

---

## 3. Per-model metrics on logged impressions (`reports/model_results.md`, 3 seeds)

Here each model ranks only the ~8 ads a user was actually shown — an easier task.

### AUC
**What it is:** probability that a random clicked ad is scored above a random non-clicked ad. 0.5 = random, 1.0 = perfect.
**Our values:** MostPop 0.5363 · SVD 0.5699 · FM 0.5648 · **ColdStart 0.5783 (best)**.
**Is it good?** Modest but above random. Click prediction on display ads is noisy: strong deep CTR
models trained on the full TaobaoAd_x1 data reach only about 0.64 (reczoo BARS benchmark), and we use
5% of users with simpler models. On new users ColdStart gets 0.5102 (close to random): no history to use.
**Raise it:** more data (100% of users), sequence models over the behaviour history (e.g. DIN-style
attention), cross features (user segment × category), real ad content.

### LogLoss
**What it is:** how far predicted click probabilities are from what happened. **Lower is better**;
predicting the average CTR (~5%) everywhere gives about 0.20.
**Our values:** FM 0.2034, ColdStart 0.2047, MostPop 0.2302 (only probabilistic models report it).
**Read as:** FM and ColdStart are about as good as predicting the average CTR (0.203); MostPop (0.2302) is worse.
Score-only models (KNN, SVD, BPR) output no probabilities, so they have no LogLoss.

### NDCG@10 / HitRate@10 on logged impressions
FM **0.5502** / 0.8951. High because lists are short (~8 ads, at least one clicked).
**Do not compare these with the Stage-2 numbers** (0.0379): different task, different candidates.

---

## 4. Speed metrics

### p50 / p95 latency
**p50:** half of the requests are faster than this. **p95:** 95% are faster — the "slow request" view.
**Budgets:** Stage 1 < 40 ms, Stage 2 < 40 ms, Stage 3 < 20 ms, end to end p95 < 50 ms (100 ms hard limit).

| stage | our p95 | budget |
|---|---|---|
| Stage 1 (OpenSearch ∥ Neptune) | 33.1 ms | 40 ✅ |
| Stage 2 (LightGBM, 17 features) | 10.9 ms | 40 ✅ |
| Stage 3 (exploration slot) | 4.0 ms | 20 ✅ |
| **sum of p95s** | **48.0 ms** | 50 ✅ |

AWS OpenSearch median search: **17.5 ms** (< 20 ms rule). In the app (Streamlit adds its own
overhead): typically 40–55 ms per request.
**Lower it:** run in the same AWS region as the services (EC2 in ap-south-1), keep caches warm,
precompute candidate pools, fewer graph hops / smaller caps, smaller models.

### Degraded users: **0**
Requests where Neptune failed and Stage 1 fell back to OpenSearch only. 0 of 4,982 test users.

---

## 5. Bias-audit metrics (training data)

| metric | value | meaning |
|---|---|---|
| Exposure Gini (ads) | 0.626 | impressions are very unequal across ads |
| Exposure Gini (advertisers) | 0.730 | even more unequal across advertisers |
| Top 1% of ads' impression share | 21.8% | a few ads dominate |
| Ads shown only once | 47.2% | half the catalog barely had a chance |
| Click rate, least vs most shown decile | 3.95% → 5.71% | popularity bias: more exposure, more clicks |
| Propensity floor (TAU) / max IPS weight | 0.0005 / 2,000 | clipping keeps IPS weights stable |

**Fix in the system:** IPS debiasing, novelty, advertiser caps and the Thompson exploration slot (Stage 3).

---

## 6. Quick answers for the Q&A

- **"Isn't NDCG 0.038 terrible?"** No: random is 0.004 and the best possible with our candidates is 0.158.
  We are 10× random and at 24% of the ceiling; the ceiling comes from Stage-1 recall (14.7%).
- **"How would you increase NDCG?"** First raise Stage-1 recall (real ad text/images, more depth,
  better graph sampling), then add features (recency, price preference) and train on 100% of users.
- **"Why did coverage drop after Stage 2?"** An accuracy-trained ranker prefers proven ads; Stage 3
  buys coverage back (+9.6%) for −4% NDCG.
- **"Why is AUC only 0.58?"** Display-ad clicks are noisy; this is typical for the dataset. NDCG on the
  ranking task is our decision metric.
- **"Is the latency real?"** Yes: measured per request on 4,982 users; p95 per stage 33.1 / 10.9 / 4.0 ms.

Sources: `reports/stage1_test.json`, `reports/stage2_results.md`, `reports/stage3_results.md`,
`reports/model_results.md`, `reranking/bias_audit.md`, `docs/capstone_scorecard.md`.
Ceiling and random baselines: computed from `data/stage1/test_candidates.parquet` with `evaluation/metrics.evaluate_lists`.
