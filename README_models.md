# Ranking Models (`models/`)

Author: Mayur  
Part of the **Ad Targeting Capstone Project**  
Seeds evaluated: `42, 43, 44`

## 1. Setup & How to Run

```bash
pip install -r requirements.txt -r requirements_models.txt
python -m data_pipeline.download
python -m data_pipeline.build_day11 --fraction 0.05 --seed 42     # capstone splits -> data/day11
```

Capstone splits (5% of users, seed 42, chronological): train **980,757** rows (48,101 users,
226,537 ads, CTR 5.21%) · val **108,973** (CTR 4.94%) · test **153,666** (18,413 users, CTR 5.16%).

```bash
python -m models.run_all --seeds 42 43 44     # every base model, 3 seeds, test = logged day-8 impressions
python -m models.stage2                       # Stage 2: rank Stage-1 pools (+ LightGBM stackers)
pytest -v tests/test_models.py tests/test_cornac_coldstart.py tests/test_latency_coldstart.py
```

Outputs: `predictions/<variant>__seed<N>.csv` (`row_id,score`, git-ignored), checkpoints in
`models/checkpoints/`, tables `reports/model_results.{csv,md}` (regenerate without retraining:
`python -m models.run_all --seeds 42 43 44 --from-predictions`) and `reports/stage2_results.md`.

---

## 2. Checkpoints

Trained artifacts are saved under `models/checkpoints/`:

- **Committed to git** (via `!` exceptions in `models/.gitignore`):
  - `models/checkpoints/fm_seed42.pt` (24.39 MB) — representative PyTorch FM checkpoint
  - `models/checkpoints/mostpop_seed42.pkl`, `mostpop_seed43.pkl`, `mostpop_seed44.pkl` (5.25 MB each)
  - `models/checkpoints/tfidf_seed42.pkl`, `tfidf_seed43.pkl`, `tfidf_seed44.pkl` (5.55 MB each)
- **Ignored by `models/.gitignore`** (larger local artifacts):
  - `fm_seed43.pt`, `fm_seed44.pt` (24.39 MB each)
  - `coldstart_seed{42,43,44}.pkl` (25.36 MB each)
  - `svd_seed{42,43,44}.pkl` (33.33 MB each)
  - `itemknn_seed{42,43,44}.pkl` (~199.8 MB each)
  - `userknn_seed{42,43,44}.pkl` (~206.5 MB each)

Regenerate all checkpoints and predictions locally:

```bash
python -m models.run_all --seeds 42 43 44
```

Load a saved checkpoint in Python:

```python
from models import common
from models.fm import FMRunner

# Load FM checkpoint by variant + seed (or directly via FMRunner.load)
fm_model = common.load_checkpoint("fm", seed=42)
# Equivalent: fm_model = FMRunner.load("fm_seed42.pt")
scores = fm_model.predict(test_df)

# Load a pickled baseline / CF / cold-start model
mostpop_model = common.load_checkpoint("mostpop_seed42.pkl")
```

---

## 3. Models & Design Choices

All modules strictly exclude `clk` and `engagement_score` from model input features (enforced by `common.assert_no_target_leakage`). Everything is fitted on `train` only, tuned on `valid` only, and evaluated on `test` once.

1. **`mostpop` (`models/baselines.py`)**
   - Empirical-Bayes smoothed ad click rate from `train`: `(clicks + alpha * global_ctr) / (impressions + alpha)`.
   - `alpha` tuned over `{1, 5, 10, 20, 50, 100}` on `valid` AUC (`alpha=1.0` selected, valid AUC `0.5382`).
   - Unseen ads fall back to `global_ctr`.

2. **`tfidf` (`models/baselines.py`)**
   - Builds structured ad documents from `cate_id`, `brand` (omitting `brand=0`), `price` tier (using train-fitted `data_pipeline.features.price_edges`), and `campaign_id`.
   - Fits `TfidfVectorizer` on unique `train` ads only, builds user profile vectors from `cate_his` and `brand_his` (omitting `brand=0`), and scores via sparse L2-normalized cosine similarity.
   - `sublinear_tf` and `btag_his` repetition weighting tuned on `valid` AUC (`sublinear_tf=False, btag_repeat=True` selected, valid AUC `0.5385`).

3. **Collaborative Filtering (`models/cf.py` using Cornac `3.3.0`)**
   - Uses aggregated `(userid, adgroup_id) -> mean(clk)` interactions from `train` (including both clicks `1` and non-clicked impressions `0`, because click-only matrices are far too sparse for explicit rating prediction).
   - **Sparsity thresholds**:
     - `itemknn` & `userknn`: `min_user_impr=10`, `min_item_impr=10`, `max_user_impr=500` -> `18,581` users, `19,222` items, `373,709` `(user, ad)` pairs. This keeps the pairwise cosine similarity matrix bounded in memory and fast (~8-9s fit on CPU). `k` tuned over `{20, 40}` on `valid` (`k=20` selected).
     - `svd`: `min_user_impr=2`, `min_item_impr=2`, `max_user_impr=500` -> `46,125` users, `119,339` items, `762,039` `(user, ad)` pairs. `(k, lambda_reg)` tuned over `{16, 32} x {0.02, 0.05}` on `valid` (`k=16, reg=0.02` selected).
   - **Fallback**: Any `(userid, adgroup_id)` pair where either user or ad is unseen in the filtered Cornac dataset falls back to `global_ctr`.
   - **`bpr`** (implicit pairwise ranking, Day 6): positives = the 49,989 clicked `(user, ad)` pairs in train (20,001 users, 31,540 ads); `(k, lambda_reg)` tuned over `{32, 64} x {0.001, 0.01}` on validation NDCG@10 (`k=32, reg=0.001`).

4. **PyTorch Factorization Machine (`models/fm.py`)**
   - Inputs (16 categorical fields):
     - User profile (8): `cms_segid`, `cms_group_id`, `final_gender_code`, `age_level`, `pvalue_level`, `shopping_level`, `occupation`, `new_user_class_level`
     - Ad features (6): `adgroup_id`, `cate_id`, `campaign_id`, `customer`, `brand`, `price_bucket` (4 train-fitted quantile buckets)
     - Context (2): `pid`, `btag`
   - Vocabulary (`min_freq=2` on `train`, index `0` reserved per field for unseen/rare IDs): `332,904` total tokens.
   - Architecture: global bias + linear embedding term + second-order FM dot-interaction term (`emb_dim=16`, `dropout=0.1`).
   - Training: mini-batch `BCEWithLogitsLoss`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `batch_size=4096`, early stopping on `valid` AUC (`patience=2`, `max_epochs=12`). Saved as `.pt` via `FMRunner.save` / `FMRunner.load`.

5. **Cold-Start Ranker (`models/coldstart.py`)**
   - **Warm rows** (user and ad both in `train`): smoothed ad CTR (`alpha=10`) + `0.35 * (user_ctr - global_ctr)`.
   - **New ads** (`adgroup_id` not in `train`): sparse cosine similarity over `{cate_id (1.0), known brand (0.7), campaign_id (0.5)}` + `0.25` price-tier match bonus against known `train` ads, taking the similarity-weighted average CTR of the top-20 most similar known ads (falling back to price-tier CTR then `global_ctr`).
   - **New users** (`userid` not in `train`): falls back to smoothed segment-within-ad CTR `(age_level, final_gender_code, adgroup_id)`, backed off to smoothed `(age_level, final_gender_code)` / `cms_segid` popularity + ad prior, and `global_ctr`.
   - **Both unseen**: blends new-ad content similarity score (`0.65`) with segment-category / segment prior (`0.35`).

---

## 4. Results

Two evaluations, both on day 8 (test), tuned on validation only:

**A. Logged impressions** (each user's shown ads ranked; `reports/model_results.md`, 3 seeds):
the cold-start model has the best AUC (0.5783), FM the best ranking metrics (NDCG@10 0.5502,
MAP@10 0.4401). Lists are short (8.3 logged ads per test user on average), so these ranking numbers are high for every model.

**B. Stage-2 task** (rank each user's ~158-ad Stage-1 pool, end to end; `reports/stage2_results.md`):

| model | NDCG@10 | MAP@10 | HitRate@10 | MRR | p95 ms |
|---|---|---|---|---|---|
| Stage-1 order (baseline) | 0.0261 | 0.0183 | 0.0609 | 0.0266 | – |
| best base ranker (ItemKNN) | 0.0196 | 0.0136 | 0.0454 | 0.0188 | 18.4 |
| FM | 0.0093 | 0.0055 | 0.0273 | 0.0081 | 114.2 |
| **LightGBM LambdaRank, deployed** | **0.0379** | **0.0269** | **0.0872** | **0.0380** | **11.0** |

### Cold-start breakdown (`coldstart`, logged impressions): see `reports/model_results.md`
New ads are 18.47% of test rows (AUC 0.5847), new users 11.06% (AUC 0.5102).

---

## 5. Key Takeaways & Honest Analysis

- Models that win on logged impressions (FM, SVD) lose badly on the real Stage-2 task: they learned
  "shown and clicked vs shown and skipped", not "which unseen candidate is relevant" (Day 13
  negative-sampling gotcha). Training a LambdaRank stacker on validation Stage-1 pools fixes this
  (+26% NDCG@10 over the Stage-1 order).
- BPR (implicit, Day 6) is the best CF model on the Stage-2 task among the fast ones (NDCG@10 0.0200)
  but still below the Stage-1 order on its own.
- The deployed ranker uses no base-ranker scores at all (features: history category / brand match,
  ad exposure and CTR, Stage-1 ranks): 97% of the full stack's NDCG at 1/34 of its latency.

---

## 6. Known Limitations

- **No timestamps** in TaobaoAd_x1: inside days 1–7 the file order is the time proxy; day 8 is truly later.
- **Unbounded Cornac scores**: ItemKNN / UserKNN / SVD / BPR scores are not probabilities, so LogLoss is `nan` for them.
- **Short logged lists** make logged-impression ranking metrics look high; the Stage-2 pool evaluation is the realistic one.
- **Anonymised IDs**: all user, category, brand and campaign IDs are integers.
