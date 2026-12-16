# Stage 2 ranking results (test, end-to-end)

4,978 test users with a click; each ranks its Stage-1 pool. Clicks Stage 1 missed count as misses. Router: warm ranker `tfidf` (a = 0.7), cold users/ads `coldstart` (c = 0.0); weights tuned on validation. Seed 42.

| model | NDCG@10 | MAP@10 | HitRate@10 | Recall@10 | MRR | Coverage@10 | Gini@10 | ΔNDCG vs Stage 1 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage1_order | 0.0261 | 0.0183 | 0.0609 | 0.0423 | 0.0266 | 0.1216 | 0.3054 | +0.0000 | - | - |
| mostpop | 0.0081 | 0.0045 | 0.0269 | 0.0177 | 0.0065 | 0.0613 | 0.5071 | -0.0180 | 0.12 | 0.17 |
| tfidf | 0.0193 | 0.0129 | 0.0496 | 0.0338 | 0.0178 | 0.1152 | 0.3372 | -0.0068 | 8.13 | 10.45 |
| itemknn | 0.0217 | 0.0147 | 0.0528 | 0.0369 | 0.0215 | 0.1218 | 0.3032 | -0.0044 | 13.4 | 14.92 |
| userknn | 0.0215 | 0.0145 | 0.0536 | 0.0368 | 0.0209 | 0.1167 | 0.3266 | -0.0046 | 12.92 | 14.6 |
| svd | 0.0113 | 0.0068 | 0.0327 | 0.0222 | 0.0096 | 0.0810 | 0.4750 | -0.0148 | 57.92 | 60.11 |
| bpr | 0.0200 | 0.0133 | 0.0504 | 0.0348 | 0.0190 | 0.0939 | 0.4413 | -0.0061 | 18.78 | 19.54 |
| fm | 0.0096 | 0.0059 | 0.0275 | 0.0183 | 0.0088 | 0.0644 | 0.5082 | -0.0165 | 89.85 | 93.38 |
| coldstart | 0.0086 | 0.0051 | 0.0257 | 0.0175 | 0.0073 | 0.0584 | 0.5184 | -0.0175 | 7.73 | 13.75 |
| router | 0.0239 | 0.0164 | 0.0589 | 0.0390 | 0.0242 | 0.1209 | 0.3083 | -0.0022 | 2.02 | 2.17 |
| **ltr_full** | 0.0339 | 0.0236 | 0.0791 | 0.0554 | 0.0341 | 0.0949 | 0.4260 | +0.0078 | 238.73 | 254.81 |
| **ltr_lean** | 0.0336 | 0.0235 | 0.0783 | 0.0537 | 0.0350 | 0.0907 | 0.4374 | +0.0075 | 44.59 | 48.5 |
| **ltr_nomodel** | 0.0328 | 0.0224 | 0.0787 | 0.0545 | 0.0332 | 0.0926 | 0.4268 | +0.0067 | 6.91 | 7.49 |

Latency = time to score one user's candidate list (Stage 2 only). `router` = blending on top of precomputed ranker scores. `ltr_*` = LightGBM LambdaRank stackers trained on validation Stage-1 pools; their latency includes computing every base-ranker score they use (`ltr_full`: all 8, `ltr_lean`: MostPop + ItemKNN + BPR, `ltr_nomodel`: none, only Stage-1 / history / popularity features).

- `ltr_full`: 38 trees; top features by gain: tfidf_norm 18%, log_train_impressions 13%, cate_hist_count 9%, coldstart_norm 6%, fm_norm 6%, mostpop_norm 5%
- `ltr_lean`: 20 trees; top features by gain: cate_hist_count 17%, log_train_impressions 15%, mostpop_norm 12%, rrf_score 11%, price 9%, cate_hist_share 7%
- `ltr_nomodel`: 16 trees; top features by gain: log_train_impressions 16%, cate_hist_count 15%, smoothed_ctr 13%, cate_hist_share 13%, price 11%, pool_rank 9%
