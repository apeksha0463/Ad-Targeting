"""Run every Day 11 step and collect the proof in results/day11/.

    python run_day11.py              # full run (downloads ~2.4 GB the first time)
    python run_day11.py --quick      # no download: tests, reranking audit and UI check only
    python run_day11.py --live       # also OpenSearch ingest + <20 ms check (docker compose up -d first)

Each step's output goes to results/day11/<step>.log and a summary to
results/day11/SUMMARY.md. Works on Windows, macOS and Linux.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "day11"
PY = sys.executable

TESTS = ["tests/test_models.py", "tests/test_no_secrets.py", "tests/test_day11_pipeline.py", "tests/test_retrieval.py",
         "tests/test_cornac_coldstart.py", "tests/test_reranking.py"]


def steps(quick, live):
    s = []
    if not quick:
        if not (ROOT / "data/raw/train.csv").exists():
            s.append(("download", [PY, "-m", "data_pipeline.download"]))
        s += [("build_day11", [PY, "-m", "data_pipeline.build_day11"]),
              ("verify_day11", [PY, "-m", "data_pipeline.verify_day11"]),
              ("mostpop_val", [PY, "-m", "models.mostpop_smoke", "--max-users", "5000"])]
    s += [("bias_audit", [PY, "-m", "reranking.bias_audit"]),
          ("rerank_tradeoff", [PY, "-m", "reranking.tradeoff"]),
          ("pytest", [PY, "-m", "pytest", "-q", "-p", "no:warnings", *TESTS])]
    if live:
        s += [("candidate_recall_ui", [PY, "-m", "retrieval.candidates", "--ui-subset"])]
        if not quick:
            s += [("opensearch_ingest", [PY, "-m", "retrieval.ingest_opensearch", "--recreate"]),
                  ("opensearch_verify", [PY, "-m", "retrieval.verify_opensearch"]),
                  ("candidate_recall", [PY, "-m", "retrieval.candidates"])]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip download/build/model steps")
    ap.add_argument("--live", action="store_true", help="also run the live OpenSearch steps")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, cmd in steps(a.quick, a.live):
        print(f"\n=== {name}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        log = p.stdout + ("\n--- stderr ---\n" + p.stderr if p.stderr.strip() else "")
        (OUT / f"{name}.log").write_text(log)
        tail = "\n".join(log.strip().splitlines()[-8:])
        print(tail)
        ok = p.returncode == 0
        rows.append((name, ok, round(time.time() - t0, 1)))
        print(f"--> {'PASS' if ok else 'FAIL'} ({rows[-1][2]} s)")
        if not ok and name in ("download", "build_day11"):
            break  # later steps need the data

    lines = ["# Day 11 run summary", "", "| step | result | seconds | log |", "|---|---|---|---|"]
    lines += [f"| {n} | {'PASS' if ok else 'FAIL'} | {sec} | `results/day11/{n}.log` |"
              for n, ok, sec in rows]
    lines += ["", "Outputs: `docs/day11_data_report.md`, `reports/day11_mostpop_val.json`,",
              "`reranking/propensities.json`, `reranking/bias_audit.md`."]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    sys.exit(0 if all(ok for _, ok, _ in rows) else 1)


if __name__ == "__main__":
    main()
