# Stage 3 reranking results (test, end-to-end)

4,978 test users with a click. Base order = Stage-2 serving ranker (`ltr_nomodel`) on each user's Stage-1 pool; each policy reorders it; `+explore` puts one Thompson-sampling pick (new or rarely shown ad) in slot 4.

| policy | NDCG@10 | MAP@10 | HitRate@10 | MRR | Coverage@10 | Gini@10 | ILD | advertisers_per_list | rare_or_new_share | ΔNDCG | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage2_only | 0.0379 | 0.0269 | 0.0872 | 0.0380 | 0.0760 | 0.5266 | 0.6739 | 8.1706 | 0.2426 | +0.0000 | 1.65 | 2.62 |
| stage2_only+explore | 0.0364 | 0.0260 | 0.0842 | 0.0368 | 0.0833 | 0.4980 | 0.6978 | 8.3220 | 0.3178 | -0.0014 | 2.21 | 3.99 |
| ips_b0.25 | 0.0335 | 0.0221 | 0.0856 | 0.0320 | 0.0793 | 0.4984 | 0.6627 | 8.0456 | 0.2653 | -0.0044 | 1.64 | 2.34 |
| mmr_l0.7 | 0.0333 | 0.0244 | 0.0733 | 0.0348 | 0.0686 | 0.5595 | 0.8555 | 9.1985 | 0.2090 | -0.0046 | 8.14 | 13.56 |
| cap2 | 0.0365 | 0.0262 | 0.0828 | 0.0373 | 0.0748 | 0.5321 | 0.7007 | 8.8769 | 0.2449 | -0.0014 | 1.74 | 3.16 |
| balanced | 0.0245 | 0.0177 | 0.0540 | 0.0254 | 0.0659 | 0.5739 | 0.9039 | 9.6396 | 0.2011 | -0.0134 | 7.46 | 11.48 |
| balanced+explore | 0.0243 | 0.0175 | 0.0534 | 0.0250 | 0.0756 | 0.5355 | 0.8988 | 9.6332 | 0.2903 | -0.0136 | 8.62 | 12.57 |
