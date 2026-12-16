# Ad Targeting Capstone Project: what was done, step by step

Team 1 · Sprint 6 Recommender Systems · Day 11–13 build log (latest first in each section).
Every number below comes from a script in this repo; the command that produced it is given.

## 0. Scope decisions

| decision | why |
|---|---|
| Dataset `reczoo/TaobaoAd_x1` (Alibaba display ads, 8 days, 25.0M impressions) | multi-modal: clicks + user profile + behaviour history + ad metadata + synthesized ad text |
| **5% of all data**, sampled **by user** (seed 42) | team decision for compute; user-level sampling keeps every user's full history intact (Day 11: never row-sample). 1,244,320 of 25,029,426 rows = 4.97% |
| Chronological split: train = first 90% of days 1–7, val = last 10% of days 1–7, test = day 8 | Day 11 guardrail `train.max < val.min < test.min`; no timestamps exist, so file order (`event_idx`) is the time proxy inside days 1–7 |
| Metrics: Stage 1 Recall@100 + p95 ms; Stage 2 NDCG@10, MAP@10, HitRate@10, Recall@10, MRR, Coverage, Gini + p95 ms | Day 12 / 13 metric rules. GAUC is not used |
| Tuning only on validation; test touched once per final run | Day 11 / 12 "zero test peeking" |

## 1. Data pipeline (`data_pipeline/`)

`python -m data_pipeline.build_day11 --fraction 0.05 --seed 42` (3 min) then `python -m data_pipeline.verify_day11` (21/21 pass).

- Raw: 21,929,911 rows (days 1–7) + 3,099,515 (day 8); MD5 verified.
- Cleaning: 0 null IDs, 0 bad labels, **1,162 exact duplicates removed** (928 + 234).
- Splits: train 980,757 rows / 48,101 users / 226,537 ads (CTR 5.21%); val 108,973 (CTR 4.94%); test 153,666 / 18,413 users (CTR 5.16%).
- Cold start: 18.47% of test rows are ads never seen in train (19,911 ads); 3,451 test users have no training impressions.
- Fusion: user profile + behaviour sequences + template ad text + 64-d ad embedding (TF-IDF + one-hot → SVD, fitted on train ads).

## 2. Stage 1: retrieval (`retrieval/`)

- OpenSearch index `team1_ads`: 257,671 ads (train ads + metadata-only cold ads), BM25 on `ad_text` + HNSW `knn_vector` (64-d, lucene, cosine). Ingest 61 s, 0 errors; live check: probe ad is top hit, median < 20 ms.
- Neptune graph (train-only interactions): 489,075 vertices, 1,580,718 edges; every `~id` prefixed `T1_<ENTITY>_<ID>`, `team=team1` on every vertex, cold ads linked by `new_in_category` only. Checks: V/E match manifest, 1 `.path()`, 0 of 100 val/test-only users present, 0 impressed edges on 100 cold ads.

Problems found and fixed on the full data:
1. **Neptune supernode timeouts.** The cold-start walk user → ad → category ← ad scanned every ad of hub categories (thousands) and timed out (30 s). Fix: separate `new_in_category` edge label for cold ads, user's top-10 categories × at most 5 new ads each, and the 3-hop walk starts from the user's 30 most-clicked ads with 15 peers per ad (re-tuned Dec 16, see step 10).
2. **Sequential calls blew the 40 ms Stage-1 budget** (p95 45 ms). Fix: BM25 + k-NN in one `msearch`, OpenSearch and Neptune called in parallel.
3. **Weak vector channel** (Recall@100 0.003 with a category-average user vector). Tuned on 300 validation users: user vector from the user's own training ads (0.014), BM25 query with top 10 categories + 5 brands (0.074 → 0.086), weighted RRF with k-NN weight 0.5 (0.088, best).
4. **Live tests wiped the local team graph** because they used the real `team1` namespace. Fix: tests run in a throw-away `T9_` / `team9_pytest` namespace and clean up only that; verify counts are scoped to the team.

Stage-1 results: see section 5.

## 3. Stage 2: ranking (`models/`)

Rankers fitted on train, tuned on validation (`python -m models.stage2 --fit-only`, cached in `data/stage2/models.pkl`):
MostPop (α=1), TF-IDF content, ItemKNN (k=20), UserKNN (k=20), SVD (k=16, λ=0.02), **BPR** (new; implicit clicks, Day 6), FM (5 epochs, early stop), ColdStart.

Hybrid router (Day 7 / 13): warm user & warm ad → α·ranker + (1−α)·Stage-1, both min-max per user; new user or new ad → cold-start model blended with Stage 1. α values tuned on validation.

Stage-2 results: see section 5.

## 4. Stage 3: reranking and app

- IPS with clipped propensities (TAU 0.0005), MMR, advertiser caps, novelty; Thompson-sampling exploration slot (position 4) for new / rarely shown ads.
- App: 3-stage funnel per request with timings, cold-start persona, non-personalised mode, evaluator mode, telemetry JSONL (impression id, hashed user id, model version, is_warm, alpha_eff, latency).

## 5. Results (test = day 8, 4,982 users with a click; full tables: `docs/capstone_scorecard.md`)

| stage | result | latency p95 |
|---|---|---|
| Stage 1 | pool Recall@100 **0.147** (BM25 0.101, weighted RRF 0.098, vector 0.010, Neptune CF 0.046, Neptune cold 0.008; random 0.0004); 18.75% of new-ad clicks in the pool | **33.1 ms** |
| Stage 2 | serving stacker NDCG@10 **0.0379** vs Stage-1 order 0.0261 (+45%); HitRate@10 0.0872 (+43%); MRR 0.0380 (+43%). Every single base ranker is below the Stage-1 order | **11.0 ms** |
| Stage 3 | exploration slot: −4.0% NDCG, Coverage@10 0.076 → 0.083, Gini@10 0.527 → 0.498, new/rare ads 24.3% → 31.8% of slots | **4.0 ms** |
| End to end | sum of stage p95s | **48.0 ms** (budget 50) |

### Step-by-step chronology (Day 13)
1. Read all 31 reference files; wrote `docs/CAPSTONE_REQUIREMENTS.md` (course rules mapped to the repo).
2. Fixed Day 11 rule breaks: Neptune `T1_` ids, scoped drop, S3 `team1/`; removed GAUC everywhere and
   added MAP@10 / HitRate@10 / end-to-end list metrics.
3. Downloaded the full dataset (Hugging Face hosts allowed in the build environment), built the 5%
   user sample (team decision), verified 21/21.
4. Ingested 257,671 ads into OpenSearch and 489k vertices / 1.58M edges into the graph; both verified.
5. Fitted 8 rankers (BPR new) on train, tuned on validation.
6. Stage 1 on the full data exposed Neptune supernode timeouts, a weak vector channel and a 45 ms p95;
   fixed (section 2) → Recall@100 0.077 → 0.111, p95 38.3 ms.
7. Stage 2: base rankers all lost to the Stage-1 order → trained LightGBM LambdaRank on validation
   pools (negatives = pool) → +26% NDCG@10; chose the 7.5 ms feature-only model for serving.
8. Stage 3 evaluated on all test users; added the Thompson exploration slot.
9. App rebuilt on the real pipeline (live Stage 2 + 3, telemetry); regenerated bias audit, EDA,
   per-model 3-seed table and docs; added latency and cold-start test gates.
10. (Dec 16, while writing the Neptune Workbench notebook) found that the 3-hop CF query restarted the
    walk with `.V(user)` after `aggregate('seen')`, once per seen ad, so its "50 most-clicked ads" cap
    kept 50 copies of one ad. Fixed with `sideEffect(...aggregate('seen'))`, re-tuned the caps to
    30 ads × 15 peers for latency, and re-ran Stage 1 → 2 → 3: Neptune CF Recall@100 0.007 → 0.046,
    pool 0.111 → 0.147, Stage-1 p95 38.3 → 33.1 ms, deployed NDCG@10 0.0328 → 0.0379. Also fixed
    `run_capstone.py` loading the local graph with 1,000-row batches (Gremlin stack overflow; default 200).

### Limitations (state them in the defense)
- No timestamps: inside days 1–7, file order stands in for time.
- Ad text is a template of IDs, so text "semantics" are limited; BM25 works on category / brand tokens.
- OpenSearch and Neptune were run on local Docker stand-ins (same versions / APIs); AWS numbers pending.
- Offline metrics use logged clicks only: an ad the user was never shown counts as not relevant.
- One seed for the Stage-2 pool evaluation (per-model logged-impression table uses 3 seeds).
