# Ad-Targeting

## Data and evaluation setup

```
git clone https://github.com/apeksha0463/Ad-Targeting.git
cd Ad-Targeting
pip install -r requirements.txt
python -m data_pipeline.download
python -m data_pipeline.prepare --fraction 0.05
```

The data is a random 5% of users (seed 42). Your row counts should be:
981,915 train, 108,743 valid, 153,900 test.

## Rules
- Don't use `clk` or `engagement_score` as model inputs.
- Save test predictions as `predictions/<variant>__seed<N>.csv` with columns `row_id,score`.
- Baseline to beat: AUC 0.5397, GAUC 0.5202.

## Day 11 deliverables (02:00 PM gate)

```
pip install -r requirements.txt
python -m data_pipeline.download
python -m data_pipeline.build_day11          # data/day11 + docs/day11_data_report.md
python -m data_pipeline.verify_day11         # 0 null IDs, train.max < val.min < test.min, cold isolated
pytest -q tests/test_day11_pipeline.py tests/test_retrieval.py tests/test_cornac_coldstart.py tests/test_reranking.py tests/test_no_secrets.py
```

| folder | what | proof |
|---|---|---|
| root, `docs/` | `SCHEMA.md`, `.env.example`, `.gitignore`, `requirements.txt`, `docs/day11_data_report.md` | `tests/test_no_secrets.py`; report lists counts, join coverage %, seed 42 |
| `data_pipeline/` | `clean.py`, `fusion.py`, `split.py` (chronological + cold-start), `build_day11.py` | `python -m data_pipeline.verify_day11`, `tests/test_day11_pipeline.py` |
| `retrieval/` | OpenSearch mapping + bulk ingest; Neptune train-only CSVs + loader | `retrieval.verify_opensearch` (_count, BM25+vector < 20 ms), `retrieval.verify_neptune` (V/E counts, 1 path) |
| `models/` | `cornac_data.py` (`BaseMethod.from_splits`), `mostpop_smoke.py` | `tests/test_cornac_coldstart.py`, `reports/day11_mostpop_val.json` |
| `reranking/`, `app/` | exposure/Gini audit, propensities (TAU=0.0005), frozen contract, Streamlit skeleton | `tests/test_reranking.py` |

Live retrieval (see `retrieval/README.md`):

```
docker compose up -d                          # local OpenSearch + Gremlin Server
cp .env.example .env                          # or point it at AWS OpenSearch / Neptune
python -m retrieval.ingest_opensearch --recreate && python -m retrieval.verify_opensearch
python -m retrieval.neptune_export && python -m retrieval.neptune_loader gremlin --drop-first
python -m retrieval.verify_neptune
```
