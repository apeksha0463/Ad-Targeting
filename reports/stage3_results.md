# Stage 3 reranking results (test, end-to-end)

4,978 test users with a click. Base order = Stage-2 serving ranker (`ltr_nomodel`) on each user's Stage-1 pool; each policy reorders it; `+explore` puts one Thompson-sampling pick (new or rarely shown ad) in slot 4.

| policy | NDCG@10 | MAP@10 | HitRate@10 | MRR | Coverage@10 | Gini@10 | ILD | advertisers_per_list | rare_or_new_share | ΔNDCG | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage2_only | 0.0328 | 0.0224 | 0.0787 | 0.0332 | 0.0926 | 0.4268 | 0.6063 | 7.6010 | 0.3655 | +0.0000 | 1.42 | 1.86 |
| stage2_only+explore | 0.0313 | 0.0215 | 0.0753 | 0.0319 | 0.0977 | 0.4099 | 0.6415 | 7.8184 | 0.4260 | -0.0015 | 2.31 | 2.83 |
| ips_b0.25 | 0.0289 | 0.0193 | 0.0725 | 0.0275 | 0.0950 | 0.4106 | 0.6054 | 7.6470 | 0.4119 | -0.0039 | 1.62 | 1.91 |
| mmr_l0.7 | 0.0304 | 0.0207 | 0.0743 | 0.0312 | 0.0887 | 0.4485 | 0.7787 | 8.5088 | 0.3543 | -0.0025 | 5.05 | 7.63 |
| cap2 | 0.0308 | 0.0215 | 0.0717 | 0.0320 | 0.0917 | 0.4330 | 0.6441 | 8.6085 | 0.3812 | -0.0021 | 1.65 | 1.95 |
| balanced | 0.0249 | 0.0172 | 0.0613 | 0.0247 | 0.0887 | 0.4444 | 0.8420 | 9.2662 | 0.3834 | -0.0079 | 5.07 | 7.68 |
| balanced+explore | 0.0238 | 0.0165 | 0.0589 | 0.0238 | 0.0941 | 0.4280 | 0.8474 | 9.2869 | 0.4531 | -0.0091 | 5.42 | 7.95 |
