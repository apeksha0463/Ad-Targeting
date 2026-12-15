# Day 11: how to add these files and get the results

## 1. Put the files in the repo

```
git clone https://github.com/apeksha0463/Ad-Targeting.git
cd Ad-Targeting
# unzip Day11_files.zip here (into the repo root), and allow overwrite
```

## 2. Install

```
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements_models.txt   # torch, needed for the model tests
```

## 3. Get the results

| command | what it does | time |
|---|---|---|
| `python run_day11.py --quick` | no download: secret scan, all tests, bias audit, UI check | ~1 min |
| `python run_day11.py` | full run: download data (2.4 GB, first time only), build data/day11, verify, MostPop val baseline, tests | 15-40 min |
| `docker compose up -d` then `python run_day11.py --live` | full run + live OpenSearch `_count` and BM25+vector query under 20 ms | +2 min |

Results are written to `results/day11/SUMMARY.md` (plus a log for each step), and the run fills in:
- `docs/day11_data_report.md`: dataset counts, join coverage %, sampling seed
- `reports/day11_mostpop_val.json`: MostPop validation baseline
- `reranking/propensities.json`, `reranking/bias_audit.md`

## 4. Run the app (lightweight, ~1 min setup)

Needs only Python. It installs just 4 packages (`app/requirements.txt`) and reads `ui_data/` (150 test users, 3,149 ads, ~5 MB, already in the repo). No dataset download, no Docker.

- Windows: double-click `run_app.bat`
- macOS/Linux: `./run_app.sh`
- or: `pip install -r app/requirements.txt` then `streamlit run app/streamlit_app.py`

It opens at http://localhost:8501. Pick a user in the sidebar (users with the most ads first), set top k, and move the debiasing slider.

To get a shareable link: after pushing, go to share.streamlit.io -> New app -> repo `apeksha0463/Ad-Targeting`, branch `main`, file `app/streamlit_app.py`. It uses `app/requirements.txt` automatically.

## 5. Commit and push

```
git add -A
git commit -m "Day 11 deliverables and results"
git push origin main
```
`data/` stays git-ignored: commit the code, `docs/`, `reports/`, `reranking/` and `results/`.

## 6. Connect AWS OpenSearch and Neptune

1. `copy .env.example .env` (Windows) or `cp .env.example .env`.
2. In `.env`: set `OPENSEARCH_MODE=aws`, `NEPTUNE_MODE=aws`, and replace every `REPLACE_WITH_...` / `xxxx`
   value (OpenSearch host, username, password; Neptune endpoint, S3 bucket, load role ARN). Details: `retrieval/README.md`.
3. Load and check:
```
python -m retrieval.ingest_opensearch --recreate
python -m retrieval.verify_opensearch
python -m retrieval.neptune_export
python -m retrieval.neptune_loader bulk
python -m retrieval.verify_neptune
```
4. In the app, open the **Live retrieval** tab (Neptune answers only from inside its VPC, e.g. the EC2 app server).
