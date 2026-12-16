# retrieval/: OpenSearch (BM25 + vector + RRF) and Neptune (Gremlin graph)

Built from the Sprint 6 Day 3 (OpenSearch) and Day 8 (Neptune) lab notebooks,
applied to the ad catalog. Walkthrough with outputs:
`notebooks/02_opensearch_neptune_integration.ipynb`. In the app: **Live retrieval** tab.
On AWS (Neptune is VPC-only): `notebooks/03_neptune_workbench.ipynb` runs in Neptune Workbench:
S3 upload, `%load`, verification, graph queries and Stage-1 graph Recall / p95 on 500 test users.

## 1. Fill in your connection details (one place: `.env`)

```
cp .env.example .env          # Windows: copy .env.example .env
```

Open `.env` and replace the placeholders:

| setting | what to put | where to find it |
|---|---|---|
| `OPENSEARCH_MODE` | `aws` (or `local` for Docker) | |
| `OPENSEARCH_HOST` | domain endpoint **without** `https://` | AWS console → OpenSearch → your domain |
| `OPENSEARCH_USER` | `REPLACE_WITH_OPENSEARCH_USERNAME` → your user | from the instructor / master user |
| `OPENSEARCH_PASSWORD` | `REPLACE_WITH_OPENSEARCH_PASSWORD` → your password | from the instructor / master user |
| `NEPTUNE_MODE` | `aws` (or `local` for Docker) | |
| `NEPTUNE_ENDPOINT` | cluster endpoint | AWS console → Neptune → cluster → Endpoints |
| `NEPTUNE_S3_BUCKET` | bucket for the bulk-load CSVs | S3 |
| `NEPTUNE_LOAD_ROLE_ARN` | role Neptune uses to read S3 | IAM → Roles (e.g. NeptuneLoadFromS3) |
| `AWS_REGION` | e.g. `ap-south-1` | |

Neptune has **no username/password**: access is by VPC (run from EC2 or Neptune
Workbench in the cluster's VPC), plus IAM if `NEPTUNE_IAM_AUTH=true`.
`.env` is git-ignored, so the real values never reach GitHub. While a value is
still a placeholder, every script stops with "Fill in X in .env".

## 2. OpenSearch

| file | purpose |
|---|---|
| `opensearch_mapping.json` | index `team1_ads`: BM25 `ad_text` (k1 1.2, b 0.75) + 64-d `embedding` (HNSW, lucene, cosine, ef_search 100) + keyword filters |
| `hybrid.py` | BM25 + k-NN in one `msearch`, weighted RRF (k-NN weight 0.5, tuned on validation) |
| `ingest_opensearch.py` | create the index and bulk-load `data/day11/ads.parquet` |
| `verify_opensearch.py` | `_count` + one hybrid BM25 + k-NN query (< 20 ms, probe ad is top hit) |
| `candidates.py` | per-user queries from history (top 10 categories + 5 brands; user vector from the user's own training ads) |
| `stage1.py` | **full Stage 1**: OpenSearch (BM25 + k-NN in one `msearch`) in parallel with Neptune, ~158-ad pool per user, Recall@100 + p50 / p95 per channel → `reports/stage1_<split>.json` |

```
python -m retrieval.ingest_opensearch --recreate      # full catalog -> team1_ads
python -m retrieval.verify_opensearch
python -m retrieval.stage1 --split test               # Stage 1 on every test user with a click
python -m retrieval.candidates --ui-subset            # small real demo -> team1_ads_ui
```

## 3. Neptune

| file | purpose |
|---|---|
| `neptune_export.py` | bulk-loader CSVs (`~id`, `~label`, typed headers). `impressed` edges from **train only**; cold-start ads as metadata-only vertices (`is_cold_start=true`) |
| `neptune_loader.py` | `bulk`: S3 upload + Neptune `/loader`; `gremlin`: batched inserts (local or small loads) |
| `verify_neptune.py` | `V()`/`E()` vs manifest, one `.path()`, 0 val/test-only users, 0 impressed edges on cold ads |
| `graph_recs.py` | Gremlin: 2-hop lookalike users; 3-hop CF (≤ 30 of the user's ads × ≤ 15 peers); cold-start via the user's top 10 categories → ≤ 5 new ads each over `new_in_category` (+ `.path()`) |

```
python -m retrieval.neptune_export                    # data/day11 -> data/neptune/*.csv
python -m retrieval.neptune_loader bulk               # AWS: S3 + bulk loader
python -m retrieval.verify_neptune
python -m retrieval.graph_recs --user <userid>
```

Neptune Workbench alternative to `neptune_loader bulk`:
`%load -s s3://<bucket>/team1/neptune/ -f csv -p OVERSUBSCRIBE --run`

## 4. Local testing (no AWS)

```
docker compose up -d                                  # OpenSearch 2.17.1 + Gremlin Server 3.7.2
RUN_LIVE_RETRIEVAL=1 pytest tests/test_retrieval.py
```
