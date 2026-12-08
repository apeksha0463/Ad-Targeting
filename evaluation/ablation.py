"""Build the ablation table from prediction files.

Teammates save one file per run:  predictions/<variant>__seed<N>.csv
with columns row_id,score (row_id from data/processed/test.parquet).
"""
import argparse
from pathlib import Path

import pandas as pd

from .metrics import evaluate


def build_table(test, pred_dir, baseline):
    rows = []
    for path in sorted(Path(pred_dir).glob("*.csv")):
        variant = path.stem.split("__seed")[0]
        pred = pd.read_csv(path)
        if pred.row_id.duplicated().any() or set(pred.row_id) != set(test.row_id):
            raise ValueError(f"{path.name}: row_id must cover each test row exactly once")
        m = test.merge(pred[["row_id", "score"]], on="row_id")
        rows.append({"variant": variant, **evaluate(m.userid, m.clk, m.score)})
    if not rows:
        raise ValueError(f"no prediction files in {pred_dir}")
    runs = pd.DataFrame(rows).groupby("variant")
    mean, std, n = runs.mean(), runs.std(), runs.size()
    if baseline not in mean.index:
        raise ValueError(f"baseline '{baseline}' not found; have {list(mean.index)}")

    table = pd.DataFrame(index=mean.index)
    table["seeds"] = n
    for col in mean.columns:
        table[col] = [f"{mean.at[v, col]:.4f}"
                      + (f" ± {std.at[v, col]:.4f}" if n[v] > 1 else "")
                      for v in mean.index]
    table["ΔAUC"] = (mean.AUC - mean.AUC[baseline]).map("{:+.4f}".format)
    table["ΔGAUC"] = (mean.GAUC - mean.GAUC[baseline]).map("{:+.4f}".format)
    order = [baseline] + [v for v in table.index if v != baseline]
    return table.loc[order].reset_index()


def to_markdown(table):
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in table.itertuples(index=False)]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/processed/test.parquet")
    ap.add_argument("--pred-dir", default="predictions")
    ap.add_argument("--baseline", default="full", help="variant the deltas compare against")
    ap.add_argument("--out", default="evaluation/results")
    a = ap.parse_args()
    test = pd.read_parquet(a.test, columns=["row_id", "userid", "clk"])
    table = build_table(test, a.pred_dir, a.baseline)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "ablation.csv", index=False)
    (out / "ablation.md").write_text(to_markdown(table), encoding="utf-8")
    print(to_markdown(table))


if __name__ == "__main__":
    main()
