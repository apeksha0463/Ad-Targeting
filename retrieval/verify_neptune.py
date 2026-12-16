"""Live Neptune proof: V()/E() counts, one .path() and a zero-leakage check.

    python -m retrieval.verify_neptune [--csv-dir data/neptune] [--data-dir data/day11]

* g.V().count() and g.E().count() must equal manifest.json from the export
* one user -impressed-> ad -in_category-> category path must exist
* no val/test-only user is in the graph, and every cold-start ad has
  zero impressed edges (cold ads exist only as metadata vertices)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import settings
from .neptune_export import vid


def cold_ad_ids(data_dir, n=50, seed=42):
    """Sample of cold-start ad vertex ids (must have zero impressed edges)."""
    d, ids = Path(data_dir), []
    for name in ("val_cold", "test_cold"):
        p = d / f"{name}.parquet"
        if p.exists():
            ads = pd.read_parquet(p, columns=["adgroup_id"]).adgroup_id.drop_duplicates()
            ids += [vid("ad", v) for v in ads.sample(min(n, len(ads)), random_state=seed)]
    return sorted(set(ids))


def leakage_probe_ids(data_dir, n=50, seed=42):
    """Vertex ids that must NOT exist: users never seen in train."""
    d = Path(data_dir)
    ids = []
    train_users = set(pd.read_parquet(d / "train.parquet", columns=["userid"]).userid)
    for name in ("val", "test"):
        p = d / f"{name}.parquet"
        if p.exists():
            u = pd.read_parquet(p, columns=["userid"]).userid.drop_duplicates()
            u = u[~u.isin(train_users)]
            ids += [vid("user", v) for v in u.sample(min(n, len(u)), random_state=seed)]
    return ids


def run(g, manifest=None, forbidden_ids=(), cold_ids=()):
    from gremlin_python.process.graph_traversal import __

    from . import neptune_export

    team = neptune_export.TEAM_NAME          # shared cluster: count only OUR vertices/edges
    v = g.V().has("team", team).count().next()
    e = g.V().has("team", team).outE().count().next()
    path = (g.V().has("team", team).hasLabel("user").outE("impressed").inV().out("in_category")
            .path().by(__.id_()).limit(1).toList())
    path_ids = [str(x) for x in path[0].objects] if path else []
    leaked = g.V(*forbidden_ids).count().next() if forbidden_ids else 0
    cold_imp = g.V(*cold_ids).inE("impressed").count().next() if cold_ids else 0
    checks = {"V().count() > 0": v > 0, "E().count() > 0": e > 0,
              "1 user->ad->category path()": len(path_ids) == 4,
              f"0 of {len(forbidden_ids)} val/test-only users in graph": leaked == 0,
              f"0 impressed edges on {len(cold_ids)} cold-start ads": cold_imp == 0}
    if manifest:
        checks["V() == manifest vertices"] = v == manifest["vertices"]
        checks["E() == manifest edges"] = e == manifest["edges"]
    return {"V_count": v, "E_count": e, "path": path_ids, "forbidden_found": leaked,
            "cold_ad_impressed_edges": cold_imp, "checks": checks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", default="data/neptune")
    ap.add_argument("--data-dir", default="data/day11")
    a = ap.parse_args(argv)

    mpath = Path(a.csv_dir) / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else None
    have = Path(a.data_dir, "train.parquet").exists()
    forbidden = leakage_probe_ids(a.data_dir) if have else []
    cold = cold_ad_ids(a.data_dir) if have else []
    g, conn = settings.gremlin_traversal()
    try:
        out = run(g, manifest, forbidden, cold)
    finally:
        conn.close()
    print(json.dumps({k: v for k, v in out.items() if k != "checks"}, indent=2))
    for name, ok in out["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(out["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
