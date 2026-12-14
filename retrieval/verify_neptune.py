"""Live Neptune proof: V()/E() counts, one .path() and a zero-leakage check.

    python -m retrieval.verify_neptune [--csv-dir data/neptune] [--data-dir data/day11]

* g.V().count() and g.E().count() must equal manifest.json from the export
* one user -impressed-> ad -in_category-> category path must exist
* no cold ad (from test_cold/val_cold) and no val/test-only user is in the graph
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import settings


def leakage_probe_ids(data_dir, n=50, seed=42):
    """Vertex ids that must NOT exist: cold ads and users never seen in train."""
    d = Path(data_dir)
    ids = []
    train_users = set(pd.read_parquet(d / "train.parquet", columns=["userid"]).userid)
    for name in ("val_cold", "test_cold"):
        p = d / f"{name}.parquet"
        if p.exists():
            ads = pd.read_parquet(p, columns=["adgroup_id"]).adgroup_id.drop_duplicates()
            ids += [f"ad:{v}" for v in ads.sample(min(n, len(ads)), random_state=seed)]
    for name in ("val", "test"):
        p = d / f"{name}.parquet"
        if p.exists():
            u = pd.read_parquet(p, columns=["userid"]).userid.drop_duplicates()
            u = u[~u.isin(train_users)]
            ids += [f"user:{v}" for v in u.sample(min(n, len(u)), random_state=seed)]
    return ids


def run(g, manifest=None, forbidden_ids=()):
    from gremlin_python.process.graph_traversal import __

    v = g.V().count().next()
    e = g.E().count().next()
    path = (g.V().hasLabel("user").outE("impressed").inV().out("in_category")
            .path().by(__.id_()).limit(1).toList())
    path_ids = [str(x) for x in path[0].objects] if path else []
    leaked = g.V(*forbidden_ids).count().next() if forbidden_ids else 0
    checks = {"V().count() > 0": v > 0, "E().count() > 0": e > 0,
              "1 user->ad->category path()": len(path_ids) == 4,
              f"0 of {len(forbidden_ids)} val/test-only vertices in graph": leaked == 0}
    if manifest:
        checks["V() == manifest vertices"] = v == manifest["vertices"]
        checks["E() == manifest edges"] = e == manifest["edges"]
    return {"V_count": v, "E_count": e, "path": path_ids,
            "forbidden_found": leaked, "checks": checks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", default="data/neptune")
    ap.add_argument("--data-dir", default="data/day11")
    a = ap.parse_args(argv)

    mpath = Path(a.csv_dir) / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else None
    forbidden = leakage_probe_ids(a.data_dir) if Path(a.data_dir, "train.parquet").exists() else []
    g, conn = settings.gremlin_traversal()
    try:
        out = run(g, manifest, forbidden)
    finally:
        conn.close()
    print(json.dumps({k: v for k, v in out.items() if k != "checks"}, indent=2))
    for name, ok in out["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(out["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
