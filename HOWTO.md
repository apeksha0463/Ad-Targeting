# Ad Targeting Capstone Project: how to run it

## 1. Get the code

```
git clone https://github.com/apeksha0463/Ad-Targeting.git
cd Ad-Targeting
```

## 2. Install

```
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements_models.txt
```

## 3. Only want to see the app? (1 minute, no data download)

- Windows: double-click `run_app.bat` · macOS/Linux: `./run_app.sh`
- or `pip install -r app/requirements.txt` then `streamlit run app/streamlit_app.py`

It opens at http://localhost:8501 with **every user (53,365 with a history) and every ad (257,671)** of the
capstone data (`ui_data/`). Type any user id or press "Random user". Stage 2 (LightGBM) and
Stage 3 run live on every click; Stage-1 pools are precomputed for every user by
`python -m models.serve_export --all-users`. The "Live retrieval" tab queries OpenSearch /
Neptune if they are reachable.

## 4. Connect OpenSearch and Neptune

- **Local (no AWS):** `docker compose up -d`, keep `OPENSEARCH_MODE=local` and `NEPTUNE_MODE=local`.
- **AWS:** `copy .env.example .env` (Windows) or `cp .env.example .env`; set `OPENSEARCH_MODE=aws`,
  `NEPTUNE_MODE=aws` and replace every `REPLACE_WITH_...` / `xxxx` value. Neptune only answers from
  inside its VPC: run from the EC2 instance (`deploy/README.md`) or Neptune Workbench.

## 5. Rebuild everything and get the results

```
python run_capstone.py                       # local Gremlin loader
python run_capstone.py --neptune-load bulk   # on AWS: S3 + Neptune bulk loader
python run_capstone.py --from stage1         # resume from a step
```

About 60–75 minutes on 4 CPUs (download 2 min, build 3 min, OpenSearch ingest 1 min,
local graph load 15 min, model fitting 7 min, Stage 1 ~4 min, Stage 2 ~5 min, Stage 3 3 min).
Writes `results/capstone/SUMMARY.md` plus:

| file | content |
|---|---|
| `docs/day11_data_report.md` | dataset counts, join coverage %, seed |
| `reports/stage1_test.json` | Recall@100 per channel, latency p50 / p95 |
| `reports/stage2_results.md` | every ranker + stackers: NDCG@10, MAP@10, HitRate@10, MRR, coverage, Gini, latency |
| `reports/stage3_results.md` | reranking policies: accuracy vs diversity / fairness, latency |
| `reranking/bias_audit.md`, `reranking/propensities.json` | exposure Gini, clipped propensities |
| `ui_data/` | app data and serving model |

Per-model results on logged impressions (3 seeds): `python -m models.run_all --seeds 42 43 44`.

## 6. Tests

```
pytest tests/                                   # offline
RUN_LIVE_RETRIEVAL=1 pytest tests/              # + live OpenSearch / Gremlin checks
```

## 7. Commit and push

```
git add -A
git commit -m "Capstone: full-data pipeline and results"
git push origin main
```
`data/` and `.env` stay git-ignored.
