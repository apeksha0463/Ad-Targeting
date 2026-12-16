# Stage 2 ranking results (test, end-to-end)

4,978 test users with a click; each ranks its Stage-1 pool. Clicks Stage 1 missed count as misses. Router: warm ranker `tfidf` (a = 0.7), cold users/ads `coldstart` (c = 0.0); weights tuned on validation. Seed 42.

| model | NDCG@10 | MAP@10 | HitRate@10 | Recall@10 | MRR | Coverage@10 | Gini@10 | ΔNDCG vs Stage 1 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage1_order | 0.0261 | 0.0183 | 0.0609 | 0.0423 | 0.0266 | 0.1216 | 0.3054 | +0.0000 | - | - |
| mostpop | 0.0075 | 0.0042 | 0.0233 | 0.0160 | 0.0061 | 0.0531 | 0.5336 | -0.0186 | 0.11 | 0.16 |
| tfidf | 0.0194 | 0.0130 | 0.0500 | 0.0339 | 0.0181 | 0.1154 | 0.3364 | -0.0067 | 10.72 | 16.84 |
| itemknn | 0.0196 | 0.0136 | 0.0454 | 0.0329 | 0.0188 | 0.1066 | 0.3875 | -0.0065 | 15.85 | 18.35 |
| userknn | 0.0192 | 0.0128 | 0.0468 | 0.0350 | 0.0173 | 0.0919 | 0.4682 | -0.0069 | 16.05 | 19.14 |
| svd | 0.0103 | 0.0065 | 0.0281 | 0.0199 | 0.0088 | 0.0650 | 0.5504 | -0.0158 | 63.84 | 69.92 |
| bpr | 0.0167 | 0.0110 | 0.0410 | 0.0309 | 0.0145 | 0.0672 | 0.6292 | -0.0094 | 19.37 | 28.56 |
| fm | 0.0093 | 0.0055 | 0.0273 | 0.0187 | 0.0081 | 0.0479 | 0.6186 | -0.0168 | 87.38 | 114.18 |
| coldstart | 0.0082 | 0.0048 | 0.0237 | 0.0169 | 0.0068 | 0.0493 | 0.5766 | -0.0180 | 7.3 | 13.25 |
| router | 0.0239 | 0.0164 | 0.0589 | 0.0392 | 0.0241 | 0.1209 | 0.3088 | -0.0022 | 1.96 | 2.23 |
| **ltr_full** | 0.0343 | 0.0232 | 0.0832 | 0.0591 | 0.0329 | 0.0794 | 0.5084 | +0.0082 | 244.62 | 296.28 |
| **ltr_lean** | 0.0357 | 0.0249 | 0.0834 | 0.0575 | 0.0367 | 0.0811 | 0.5002 | +0.0096 | 46.8 | 56.88 |
| **ltr_nomodel** | 0.0379 | 0.0269 | 0.0872 | 0.0608 | 0.0380 | 0.0760 | 0.5266 | +0.0118 | 9.98 | 10.95 |

Latency = time to score one user's candidate list (Stage 2 only). `router` = blending on top of precomputed ranker scores. `ltr_*` = LightGBM LambdaRank stackers trained on validation Stage-1 pools; their latency includes computing every base-ranker score they use (`ltr_full`: all 8, `ltr_lean`: MostPop + ItemKNN + BPR, `ltr_nomodel`: none, only Stage-1 / history / popularity features).

- `ltr_full`: 27 trees; top features by gain: tfidf_norm 19%, log_train_impressions 14%, rrf_score 6%, pool_rank 6%, fm_norm 6%, mostpop_norm 5%
- `ltr_lean`: 9 trees; top features by gain: log_train_impressions 18%, rrf_score 12%, mostpop_norm 11%, cate_hist_count 11%, price 9%, pool_rank 9%
- `ltr_nomodel`: 58 trees; top features by gain: log_train_impressions 21%, price 14%, smoothed_ctr 11%, pool_rank 10%, cate_hist_share 9%, rrf_score 9%
