# SCHEMA

All data files are rebuilt by scripts and are git-ignored under `data/`, except the
small `ui_data/` files and the `reranking/` outputs. IDs are anonymised integers.

## 1. Raw: `data/raw/{train,test}.csv` (TaobaoAd_x1)

`train.csv` = days 1-7, `test.csv` = day 8. 21 columns, one row per ad impression.

| column | type | group | meaning |
|---|---|---|---|
| clk | int {0,1} | label | 1 = clicked. **Target only, never an input.** |
| btag_his | str `a^b^c` | history | behaviour type codes of past actions (1-4, meanings assumed in `config.py`) |
| cate_his | str `a^b^c` | history | categories of past actions |
| brand_his | str `a^b^c` | history | brands of past actions |
| userid | int | user | anonymous user ID |
| cms_segid, cms_group_id | int | user | anonymous micro-group / group |
| final_gender_code | int | user | 1 male, 2 female |
| age_level | int 0-6 | user | age bucket |
| pvalue_level | int 0-3 | user | consumption grade (0 unknown) |
| shopping_level | int 1-3 | user | shopping depth |
| occupation | int {0,1} | user | 1 = college student |
| new_user_class_level | int 0-4 | user | city tier (0 unknown) |
| adgroup_id | int | ad | **item ID** |
| cate_id, campaign_id, customer | int | ad | category, campaign, advertiser |
| brand | int | ad | brand (0 = unknown/rare) |
| price | float 0-1 | ad | scaled price |
| pid | int {0,1} | context | ad slot / scenario |
| btag | int | context | behaviour type of the record |

## 2. Day 11 splits: `data/day11/{train,val,test}.parquet`

Built by `python -m data_pipeline.build_day11`. All raw columns (histories parsed to
`list[int]`, last 50 kept), plus:

| column | type | meaning |
|---|---|---|
| row_id | int64 | 0..n-1 within the split; key for prediction files |
| event_idx | int64 | global time-order proxy: position in train.csv; for test.csv, its position + the number of rows in train.csv. `train.max < val.min < test.min` |
| hist_len | int | history length |
| cate_affinity, brand_affinity | float 0-1 | weighted share of history matching the ad's category/brand (history only, safe input) |
| engagement_score | float 0-1 | `0.7*clk + 0.2*cate_affinity + 0.1*brand_affinity`. **Contains clk: target only.** |
| ad_text | str | template sentence from ad attributes (price tier, category, brand, advertiser, campaign) |
| user_in_train | bool | user appears in train |
| ad_in_train | bool | ad appears in train (False = cold item) |

Cold-start files: `val_warm`, `val_cold`, `test_warm`, `test_cold` (same columns).
`*_cold` = rows whose `adgroup_id` is not in train; `warm ∪ cold = split`.

Primary key: `(split, row_id)`; `event_idx` is unique across all three splits.

## 3. Fusion tables

`data/day11/ads.parquet`: one row per ad seen in any split.

| column | type | meaning |
|---|---|---|
| adgroup_id | int64 | PK |
| cate_id, campaign_id, customer, brand, price | | ad metadata |
| price_tier | str | budget / lower-mid / upper-mid / premium (edges fitted on train) |
| ad_text | str | BM25 text field |
| embedding | list[float32], len 64 | L2-normalised; TF-IDF(ad_text) + one-hot -> SVD, fitted on train ads |
| train_impressions, train_clicks | int64 | exposure counted on train only (0 for cold ads) |
| in_train | bool | warm catalog flag |

`data/day11/users.parquet`: one row per train user: `userid` (PK) + 8 profile columns.

`data/day11/stats.json`: every count in `docs/day11_data_report.md`.

## 4. OpenSearch index `team1_ads` (`retrieval/opensearch_mapping.json`)

`_id` = adgroup_id. Fields: keyword IDs (`adgroup_id, cate_id, campaign_id, customer,
brand, price_tier`), `price` float, `ad_text` text (BM25, k1 1.2, b 0.75),
`train_impressions/train_clicks` integer, `in_train` boolean, `embedding` knn_vector
(dim 64, HNSW, lucene, cosine). The mapping is `dynamic: strict`.

## 5. Neptune graph (`retrieval/neptune_export.py`, train only)

Gremlin bulk-load CSVs in `data/neptune/`:

| file | ~label | ~id | properties |
|---|---|---|---|
| vertices_user.csv | user | `user:<userid>` | age_level, final_gender_code, cms_segid, cms_group_id, pvalue_level, shopping_level, occupation, new_user_class_level (Int) |
| vertices_ad.csv | ad | `ad:<adgroup_id>` | price (Double), campaign_id (Int), is_cold_start (Bool: true = ad never seen in train, metadata edges only) |
| vertices_category.csv | category | `category:<cate_id>` | |
| vertices_brand.csv | brand | `brand:<brand>` (brand 0 skipped) | |
| vertices_advertiser.csv | advertiser | `advertiser:<customer>` | |
| edges_impressed.csv | impressed | `impressed:<n>` user -> ad | impressions (Int), clicks (Int); **train only**, never to a cold ad |
| edges_in_category.csv | in_category | ad -> category | |
| edges_has_brand.csv | has_brand | ad -> brand | |
| edges_by_advertiser.csv | by_advertiser | ad -> advertiser | |

`manifest.json` holds the vertex/edge counts checked by `retrieval/verify_neptune.py`.

## 6. Reranking

`reranking/propensities.json`:
`{"tau": 0.0005, "eta": 1.0, "default": 0.0005, "source": str, "formula": str, "propensities": {"<adgroup_id>": float}}`.
Every value is in [0.0005, 1]. `reranking/bias_audit.json` holds the exposure Gini, the
top-k share and CTR by popularity decile.

Frozen contract `reranking/contract.py` / `contract_v1.json` (v1.0.0):
`Candidate(adgroup_id, score, cate_id, customer, brand, price)` ->
`RerankRequest(userid, candidates, k, pid)` ->
`RerankResponse(userid, items: RankedAd(adgroup_id, rank, base_score, propensity, final_score), reranker, contract_version)`.

## 7. Model outputs

- `predictions/<variant>__seed<N>.csv`: `row_id,score`
- `reports/day11_mostpop_val.json`: Cornac MostPop val metrics (Recall@10, NDCG@10, Precision@10, AUC)
