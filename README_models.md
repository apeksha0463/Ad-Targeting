# Ranking Models (`models/`)

Author: Mayur  
Branch: `feat/models`  
Seeds evaluated: `42, 43, 44`

## 1. Setup & How to Run

Install base and model-specific dependencies (from repository root):

```bash
pip install -r requirements.txt
pip install -r requirements_models.txt
python -m data_pipeline.download
python -m data_pipeline.prepare --fraction 0.05
```

Verified split sizes (`fraction=0.05`, `seed=42`):
- `data/processed/train.parquet`: **981,915** rows (50,165 users, 229,447 ads, CTR 5.18%)
- `data/processed/valid.parquet`: **108,743** rows (28,600 users, CTR 5.17%)
- `data/processed/test.parquet`: **153,900** rows (18,413 users, CTR 5.15%)

Run all models across seeds `42, 43, 44`:

```bash
python -m models.run_all --seeds 42 43 44
```

Run individual modules:

```bash
python -m models.baselines --seed 42
python -m models.cf --seed 42
python -m models.fm --seed 42
python -m models.coldstart --seed 42
```

Run unit tests:

```bash
pytest -v tests/test_models.py
```

Outputs generated:
- Test predictions: `predictions/<variant>__seed<N>.csv` (exact columns `row_id,score`)
- Model checkpoints: `models/checkpoints/<variant>_seed<N>.{pkl,pt}` (ignored via `models/.gitignore`)
- Aggregated tables: `reports/model_results.csv` and `reports/model_results.md`

---

## 2. Models & Design Choices

All modules strictly exclude `clk` and `engagement_score` from model input features (enforced by `common.assert_no_target_leakage`). Everything is fitted on `train` only, tuned on `valid` only, and evaluated on `test` once.

1. **`mostpop` (`models/baselines.py`)**
   - Empirical-Bayes smoothed ad click rate from `train`: `(clicks + alpha * global_ctr) / (impressions + alpha)`.
   - `alpha` tuned over `{1, 5, 10, 20, 50, 100}` on `valid` AUC (`alpha=1.0` selected, valid AUC `0.5409`).
   - Unseen ads fall back to `global_ctr`.

2. **`tfidf` (`models/baselines.py`)**
   - Builds structured ad documents from `cate_id`, `brand` (omitting `brand=0`), `price` tier (using train-fitted `data_pipeline.features.price_edges`), and `campaign_id`.
   - Fits `TfidfVectorizer` on unique `train` ads only, builds user profile vectors from `cate_his` and `brand_his` (omitting `brand=0`), and scores via sparse L2-normalized cosine similarity.
   - `sublinear_tf` and `btag_his` repetition weighting tuned on `valid` AUC (`sublinear_tf=False, btag_repeat=False` selected, valid AUC `0.5392`).

3. **Collaborative Filtering (`models/cf.py` using Cornac `3.3.0`)**
   - Uses aggregated `(userid, adgroup_id) -> mean(clk)` interactions from `train` (including both clicks `1` and non-clicked impressions `0`, because click-only matrices are far too sparse for explicit rating prediction).
   - **Sparsity thresholds**:
     - `itemknn` & `userknn`: `min_user_impr=10`, `min_item_impr=10`, `max_user_impr=500` -> `19,203` users, `19,143` items, ~`371.9k` `(user, ad)` pairs. This keeps the pairwise cosine similarity matrix bounded in memory and fast (~8-9s fit on CPU). `k` tuned over `{20, 40}` on `valid` (`k=20` selected).
     - `svd`: `min_user_impr=2`, `min_item_impr=2`, `max_user_impr=500` -> `47,612` users, `120,407` items, ~`760.8k` `(user, ad)` pairs. `(k, lambda_reg)` tuned over `{16, 32} x {0.02, 0.05}` on `valid` (`k=16, reg=0.02` selected).
   - **Fallback**: Any `(userid, adgroup_id)` pair where either user or ad is unseen in the filtered Cornac dataset falls back to `global_ctr`.

4. **PyTorch Factorization Machine (`models/fm.py`)**
   - Inputs (16 categorical fields):
     - User profile (8): `cms_segid`, `cms_group_id`, `final_gender_code`, `age_level`, `pvalue_level`, `shopping_level`, `occupation`, `new_user_class_level`
     - Ad features (6): `adgroup_id`, `cate_id`, `campaign_id`, `customer`, `brand`, `price_bucket` (4 train-fitted quantile buckets)
     - Context (2): `pid`, `btag`
   - Vocabulary (`min_freq=2` on `train`, index `0` reserved per field for unseen/rare IDs): `335,164` total tokens.
   - Architecture: global bias + linear embedding term + second-order FM dot-interaction term (`emb_dim=16`, `dropout=0.1`).
   - Training: mini-batch `BCEWithLogitsLoss`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `batch_size=4096`, early stopping on `valid` AUC (`patience=2`, `max_epochs=12`). Saved as `.pt` via `FMRunner.save` / `FMRunner.load`.

5. **Cold-Start Ranker (`models/coldstart.py`)**
   - **Warm rows** (user and ad both in `train`): smoothed ad CTR (`alpha=10`) + `0.35 * (user_ctr - global_ctr)`.
   - **New ads** (`adgroup_id` not in `train`): sparse cosine similarity over `{cate_id (1.0), known brand (0.7), campaign_id (0.5)}` + `0.25` price-tier match bonus against known `train` ads, taking the similarity-weighted average CTR of the top-20 most similar known ads (falling back to price-tier CTR then `global_ctr`).
   - **New users** (`userid` not in `train`): falls back to smoothed segment-within-ad CTR `(age_level, final_gender_code, adgroup_id)`, backed off to smoothed `(age_level, final_gender_code)` / `cms_segid` popularity + ad prior, and `global_ctr`.
   - **Both unseen**: blends new-ad content similarity score (`0.65`) with segment-category / segment prior (`0.35`).

---

## 3. Results (Test Split, Seeds `42, 43, 44`)

Reference baseline from `README.md`: **AUC = 0.5397, GAUC = 0.5202**.

| variant | seeds | AUC | LogLoss | GAUC | NDCG@5 | Recall@5 | NDCG@10 | Recall@10 | MRR | ΔAUC | ΔGAUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mostpop | 3 | 0.5404 ± 0.0000 | 0.2306 ± 0.0000 | 0.5194 ± 0.0000 | 0.4902 ± 0.0011 | 0.6919 ± 0.0004 | 0.5436 ± 0.0010 | 0.8378 ± 0.0009 | 0.4694 ± 0.0017 | +0.0007 | -0.0008 |
| tfidf | 3 | 0.5412 ± 0.0000 | 0.3650 ± 0.0000 | 0.5123 ± 0.0000 | 0.4742 ± 0.0010 | 0.6802 ± 0.0002 | 0.5314 ± 0.0006 | 0.8371 ± 0.0011 | 0.4504 ± 0.0014 | +0.0015 | -0.0079 |
| itemknn | 3 | 0.5293 ± 0.0003 | nan | 0.5108 ± 0.0005 | 0.4762 ± 0.0028 | 0.6731 ± 0.0013 | 0.5327 ± 0.0023 | 0.8284 ± 0.0004 | 0.4591 ± 0.0033 | -0.0104 | -0.0094 |
| userknn | 3 | 0.5340 ± 0.0002 | nan | 0.5114 ± 0.0002 | 0.4765 ± 0.0034 | 0.6771 ± 0.0033 | 0.5319 ± 0.0020 | 0.8298 ± 0.0010 | 0.4589 ± 0.0032 | -0.0057 | -0.0088 |
| svd | 3 | 0.5757 ± 0.0006 | nan | 0.5193 ± 0.0009 | 0.4869 ± 0.0021 | 0.6876 ± 0.0019 | 0.5427 ± 0.0012 | 0.8406 ± 0.0018 | 0.4676 ± 0.0020 | +0.0360 | -0.0009 |
| fm | 3 | 0.5671 ± 0.0021 | 0.2022 ± 0.0013 | **0.5374 ± 0.0041** | **0.4937 ± 0.0020** | **0.6931 ± 0.0032** | **0.5487 ± 0.0023** | **0.8439 ± 0.0023** | **0.4739 ± 0.0020** | +0.0274 | **+0.0172** |
| coldstart | 3 | **0.5826 ± 0.0000** | 0.2048 ± 0.0000 | 0.5218 ± 0.0000 | 0.4899 ± 0.0006 | 0.6895 ± 0.0004 | 0.5449 ± 0.0005 | 0.8400 ± 0.0004 | 0.4708 ± 0.0007 | **+0.0429** | +0.0016 |

### Cold-Start Test Subset Breakdown (`coldstart` model)

| subset | test_rows | share | AUC | GAUC | NDCG@10 | Recall@10 |
|---|---|---|---|---|---|---|
| all_test | 153,900 | 100.00% | 0.5826 | 0.5218 | 0.5449 | 0.8400 |
| new_ad_rows | 22,513 | 14.63% | 0.5981 | 0.5509 | 0.7088 | 0.9122 |
| new_user_rows | 14,479 | 9.41% | 0.5171 | 0.4879 | 0.6395 | 0.9221 |
| both_cold_rows | 2,199 | 1.43% | 0.4906 | 0.4666 | 0.7872 | 0.9502 |
| warm_rows | 119,107 | 77.39% | 0.5870 | 0.5223 | 0.5521 | 0.8469 |

---

## 4. Key Takeaways & Honest Analysis

- **PyTorch FM (`fm`)** is the strongest *personalized per-user ranking* model: it beats the baseline on both **GAUC (`0.5374` vs `0.5202`, `+0.0172`)** and **AUC (`0.5671` vs `0.5397`, `+0.0274`)**, and achieves the best **LogLoss (`0.2022`)**, **NDCG@5/10**, **Recall@5/10**, and **MRR (`0.4739`)**.
- **Cold-start (`coldstart`)** achieves the highest overall **AUC (`0.5826`, `+0.0429`)** and beats baseline **GAUC (`0.5218`)** by combining user propensity bias with metadata similarity on the **22,513** unseen-ad test rows (where it reaches **AUC `0.5981`**, **GAUC `0.5509`**).
- **Cornac `svd`** beats the baseline AUC (`0.5757`, `+0.0360`) and matches baseline GAUC (`0.5193`).
- **`itemknn` (`0.5293`) and `userknn` (`0.5340`) do not beat the `0.5397` baseline**: after `(min_user=10, min_item=10)` filtering, ~60% of test `(user, ad)` pairs fall outside the CF support and receive a constant `global_ctr` fallback, and pure ID-cooccurrence KNN ignores rich ad/user metadata on day 8.
- **`tfidf`** slightly improves global AUC (`0.5412`) over `mostpop` (`0.5404`) via category/brand matching, but cosine similarity is not calibrated as a probability (`LogLoss=0.3650`) and lags in per-user `GAUC` (`0.5123`).
- **Unseen users (`new_user_rows`, 9.41% of test)** remain hard (`AUC=0.5171`, `GAUC=0.4879`) because coarse demographic segments (`age_level + final_gender_code`, `cms_segid`) carry weak per-ad preference signal without user history.

---

## 5. Known Limitations

- **Metric availability**: `evaluation/metrics.py` computes `AUC`, `LogLoss`, `GAUC`, `NDCG@5`, `Recall@5`, `NDCG@10`, `Recall@10`, and `MRR`. `HitRate@10` is not implemented in Atif's evaluation module, so `run_all.py` reports the exact metrics returned by `evaluation.metrics.evaluate`.
- **Validation vs. test split shift**: `valid` is a random 10% sample from days 1–7, whereas `test` is day 8 (chronological). Models with user/ad ID parameters (`svd`, `fm`, `itemknn`/`userknn`) score higher on `valid` than on `test` because user/ad overlap with `train` is higher in days 1–7.
- **Unbounded Cornac scores**: Cornac `ItemKNN`, `UserKNN`, and `SVD` emit raw rating predictions that can lie slightly outside `[0, 1]`, so Atif's `evaluate()` reports `LogLoss = nan` for those three variants.
- **Short impression lists**: Ranking metrics evaluate each user's logged day-8 impressions (often short lists), which makes `Recall@10` appear high (`~0.83–0.84`) across all models.
- **Anonymised IDs**: All user, category, brand, and campaign IDs are anonymised integers.
