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

## 4. See the UI on the small subset

```
streamlit run app/streamlit_app.py
```
It opens at http://localhost:8501. The UI uses only `ui_data/` (already in the repo: 150 test users, 3,149 ads), so it needs no download.

## 5. Commit and push

```
git add -A
git commit -m "Day 11 deliverables and results"
git push origin main
```
`data/` stays git-ignored: commit the code, `docs/`, `reports/`, `reranking/` and `results/`.
