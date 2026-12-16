# Day 12–13 retro: Ad Targeting Capstone Project

Numbers: `docs/capstone_scorecard.md`.

## Day 12: candidate generation and baselines

**Delivered.** Stage-1 Recall@100 script for OpenSearch RRF **and** Neptune (`retrieval/stage1.py`);
baseline ladder MostPop → TF-IDF → Cornac CF (ItemKNN, UserKNN, SVD) + BPR, all tuned on validation
(`models/stage2.py`, `models/run_all.py`); automated cold-start and latency assertions
(`tests/test_latency_coldstart.py`).

**Biggest blocker: Neptune supernodes.** On the full graph the cold-start walk
user → ad → category ← ad timed out (30 s): one category links to thousands of ads, and heavy users
start the walk from hundreds of ads. Root cause: unbounded fan-out at both ends. Fix: cold ads get
their own edge label (`new_in_category`), the walk starts from the user's top 10 categories and takes at
most 5 new ads each, the 3-hop walk starts from at most 30 of the user's ads with 15 peers per ad (re-tuned Dec 16 after the `sideEffect` fix).
p95 fell from timeouts to ~10–28 ms.

**Second blocker: latency budget.** BM25 then k-NN then Neptune, one after another, gave p95 45 ms.
Fix: one `msearch` for BM25 + k-NN, and OpenSearch in parallel with Neptune → p95 38.3 ms (33.1 ms after the Dec 16 3-hop fix).

**Metric logic.** Recall@100 for Stage 1 (the pool must contain the click), NDCG@10 / MAP@10 /
HitRate@10 / MRR for Stage 2 (order of the top slots), Coverage and Gini for marketplace health. RMSE is
meaningless for clicks; AUC over logged impressions does not measure ranking an unseen pool.

**Guardrail that saved us.** Live tests deleted the local team graph because they used the real
`team1` namespace. They now run in `T9_` / `team9_pytest` and clean up only that, and verification
counts are scoped to the team, so this can never happen on the shared cluster.

## Day 13: heavy ranking and hybridization

**Delivered.** LightGBM LambdaRank stacker trained on validation Stage-1 pools (`models/ltr.py`);
weighted hybrid router (min-max per user, cold users and ads routed to the cold-start model); evaluation
log with NDCG lift over Stage 1 (`reports/stage2_results.md`); exploration slot (`reranking/bandit.py`).

**Data surprise.** Every single base ranker was *worse* than the Stage-1 order, including FM and SVD,
which looked best on logged impressions. They were trained to separate shown-and-clicked from
shown-and-skipped ads, but Stage 2 ranks ads the user never saw. This is the Day 13 "negative
sampling bias" gotcha. Training the stacker on the Stage-1 pool itself gave +26% NDCG@10.

**Trade-offs chosen.**
- Serve the feature-only stacker (p95 11.0 ms, NDCG@10 0.0379) instead of the full stack (296 ms,
  0.0343): on the Dec 16 pools it is both the most accurate and 27× faster.
- Default Stage 3 = exploration slot: −4.0% NDCG for +9.6% coverage and more new-ad exposure.
- The weighted α-router (Day 7) was kept as a baseline: it never beat Stage 1 here (0.0239).

**Next action.** Deploy on the in-VPC EC2 against the team's AWS OpenSearch and Neptune, re-run
`retrieval.verify_*` there, and record live p95 and telemetry for the Day 15 defense.
