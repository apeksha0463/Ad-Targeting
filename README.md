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
