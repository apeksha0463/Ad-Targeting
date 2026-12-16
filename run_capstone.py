"""Ad Targeting Capstone Project: run the whole pipeline end to end and collect the proof.

    python run_capstone.py                       # everything (local Docker stand-ins by default)
    python run_capstone.py --from stage1         # resume from a step
    python run_capstone.py --neptune-load bulk   # on AWS: S3 + Neptune bulk loader

Needs OpenSearch and Neptune reachable as configured in .env
(OPENSEARCH_MODE / NEPTUNE_MODE = local -> `docker compose up -d`, or aws).
Each step's output goes to results/capstone/<step>.log; summary in results/capstone/SUMMARY.md.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "capstone"
PY = sys.executable


def steps(neptune_load):
    load = ([PY, "-m", "retrieval.neptune_loader", "bulk"] if neptune_load == "bulk" else
            [PY, "-c", "from retrieval import neptune_loader as n; "
                       "print(n.gremlin_load('data/neptune', batch=1000, drop_first=True))"])
    ui = ("import pandas as pd; from retrieval import stage1; "
          "u = pd.read_parquet('ui_data/ui_test_subset.parquet', columns=['userid']).userid.unique().tolist(); "
          "from retrieval import settings; print(stage1.run('data/day11', 'test', settings.opensearch_index(), users=u, tag='ui')['users'])")
    return [
        ("download", [PY, "-m", "data_pipeline.download"]),
        ("build", [PY, "-m", "data_pipeline.build_day11", "--fraction", "0.05", "--seed", "42"]),
        ("verify_data", [PY, "-m", "data_pipeline.verify_day11"]),
        ("ui_subset", [PY, "-m", "data_pipeline.ui_subset", "--data-dir", "data/day11", "--out", "ui_data"]),
        ("opensearch_ingest", [PY, "-m", "retrieval.ingest_opensearch", "--recreate", "--include-cold"]),
        ("opensearch_verify", [PY, "-m", "retrieval.verify_opensearch"]),
        ("neptune_export", [PY, "-m", "retrieval.neptune_export"]),
        ("neptune_load", load),
        ("neptune_verify", [PY, "-m", "retrieval.verify_neptune"]),
        ("mostpop_val", [PY, "-m", "models.mostpop_smoke", "--max-users", "5000"]),
        ("fit_rankers", [PY, "-m", "models.stage2", "--fit-only", "--refit"]),
        ("stage1", [PY, "-m", "retrieval.stage1", "--split", "test"]),
        ("stage1_val", [PY, "-m", "retrieval.stage1", "--split", "val"]),
        ("stage1_ui", [PY, "-c", ui]),
        ("stage2", [PY, "-m", "models.stage2"]),
        ("serve_export", [PY, "-m", "models.serve_export"]),
        ("bias_audit", [PY, "-m", "reranking.bias_audit"]),
        ("stage3", [PY, "-m", "reranking.stage3_eval"]),
        ("tradeoff_ui", [PY, "-m", "reranking.tradeoff"]),
        ("pytest", [PY, "-m", "pytest", "-q", "-p", "no:warnings", "tests/"]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default=None, help="first step to run")
    ap.add_argument("--neptune-load", choices=["gremlin", "bulk"], default="gremlin")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = steps(a.neptune_load)
    names = [n for n, _ in todo]
    if a.start:
        todo = todo[names.index(a.start):]
    if (ROOT / "data/raw/train.csv").exists():
        todo = [s for s in todo if s[0] != "download"]
    rows = []
    for name, cmd in todo:
        print(f"\n=== {name}", flush=True)
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        log = p.stdout + ("\n--- stderr ---\n" + p.stderr if p.stderr.strip() else "")
        (OUT / f"{name}.log").write_text(log)
        ok = p.returncode == 0
        rows.append((name, ok, round(time.time() - t0, 1)))
        print("\n".join(log.strip().splitlines()[-4:]))
        print(f"--> {'PASS' if ok else 'FAIL'} ({rows[-1][2]} s)")
        if not ok:
            break
    lines = ["# Capstone pipeline run", "", "| step | result | seconds |", "|---|---|---|"]
    lines += [f"| {n} | {'PASS' if ok else 'FAIL'} | {s} |" for n, ok, s in rows]
    lines += ["", "Results: `docs/day11_data_report.md`, `reports/stage1_test.json`, "
              "`reports/stage2_results.md`, `reports/stage3_results.md`, `reranking/bias_audit.md`."]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if all(ok for _, ok, _ in rows) else 1)


if __name__ == "__main__":
    main()
