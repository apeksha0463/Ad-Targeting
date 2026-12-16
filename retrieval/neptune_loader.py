"""Load the train-only Neptune CSVs.

Two modes:

  bulk     (Amazon Neptune) upload the CSVs to S3 and start the Neptune bulk
           loader (POST /loader), then poll until it finishes.
             python -m retrieval.neptune_loader bulk --csv-dir data/neptune
           needs NEPTUNE_ENDPOINT, NEPTUNE_S3_BUCKET, NEPTUNE_LOAD_ROLE_ARN, AWS_REGION

  gremlin  insert through Gremlin in batches. Works with a local Gremlin
           Server (docker run -p 8182:8182 tinkerpop/gremlin-server) and with
           Neptune for small graphs.
             python -m retrieval.neptune_loader gremlin --csv-dir data/neptune
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from . import settings

CASTS = {"Int": int, "Long": int, "Double": float, "Float": float, "String": str,
         "Bool": lambda v: v if isinstance(v, bool) else str(v).strip().lower() == "true"}


# ---------------------------------------------------------------- bulk (S3)
def upload_to_s3(csv_dir, bucket, prefix):
    import boto3

    s3 = boto3.client("s3", region_name=settings.env("AWS_REGION"))
    for f in sorted(Path(csv_dir).glob("*.csv")):
        s3.upload_file(str(f), bucket, f"{prefix}/{f.name}")
        print("uploaded", f"s3://{bucket}/{prefix}/{f.name}")
    return f"s3://{bucket}/{prefix}/"


def start_bulk_load(source):
    import requests

    url = settings.neptune_http_url() + "/loader"
    body = json.dumps({"source": source, "format": "csv",
                       "iamRoleArn": settings.env("NEPTUNE_LOAD_ROLE_ARN"),
                       "region": settings.env("AWS_REGION", "us-east-1"),
                       "failOnError": "TRUE", "parallelism": "MEDIUM",
                       "updateSingleCardinalityProperties": "TRUE", "queueRequest": "TRUE"})
    headers = {"Content-Type": "application/json",
               **settings.neptune_sigv4_headers("POST", url, body)}
    r = requests.post(url, data=body, headers=headers, timeout=60)
    r.raise_for_status()
    return r.json()["payload"]["loadId"]


def wait_for_load(load_id, poll=10):
    import requests

    url = f"{settings.neptune_http_url()}/loader/{load_id}"
    while True:
        r = requests.get(url, headers=settings.neptune_sigv4_headers("GET", url), timeout=60)
        r.raise_for_status()
        status = r.json()["payload"]["overallStatus"]
        print(json.dumps(status))
        if status["status"] not in ("LOAD_NOT_STARTED", "LOAD_IN_PROGRESS", "LOAD_IN_QUEUE"):
            return status
        time.sleep(poll)


# ------------------------------------------------------------------ gremlin
def _props(row, cols):
    out = {}
    for c in cols:
        name, _, typ = c.partition(":")
        v = row[c]
        if pd.notna(v):
            out[name] = CASTS.get(typ or "String", str)(v)
    return out


def drop_team(g, team=None, batch=5000):
    """Delete ONLY this team's vertices (and their edges). Never g.V().drop() on a
    shared cluster: other teams' graphs live in the same Neptune database."""
    from .neptune_export import TEAM_NAME

    team = team or TEAM_NAME
    total = 0
    while True:
        n = g.V().has("team", team).limit(batch).count().next()
        if not n:
            return total
        g.V().has("team", team).limit(batch).drop().iterate()
        total += n


def gremlin_load(csv_dir, batch=200, drop_first=False):
    from gremlin_python.process.graph_traversal import __
    from gremlin_python.process.traversal import T

    g, conn = settings.gremlin_traversal()
    try:
        if drop_first:
            drop_team(g)
        n_v = n_e = 0
        for f in sorted(Path(csv_dir).glob("vertices_*.csv")):
            df = pd.read_csv(f)
            pcols = [c for c in df.columns if not c.startswith("~")]
            for s in range(0, len(df), batch):
                t = g
                for _, r in df.iloc[s:s + batch].iterrows():
                    t = t.addV(r["~label"]).property(T.id, r["~id"])
                    for k, v in _props(r, pcols).items():
                        t = t.property(k, v)
                t.iterate()
            n_v += len(df)
        for f in sorted(Path(csv_dir).glob("edges_*.csv")):
            df = pd.read_csv(f)
            pcols = [c for c in df.columns if not c.startswith("~")]
            for s in range(0, len(df), batch):
                t = g
                for _, r in df.iloc[s:s + batch].iterrows():
                    t = (t.V(r["~from"]).addE(r["~label"]).to(__.V(r["~to"]))
                         .property(T.id, r["~id"]))
                    for k, v in _props(r, pcols).items():
                        t = t.property(k, v)
                t.iterate()
            n_e += len(df)
        return {"vertices_loaded": n_v, "edges_loaded": n_e}
    finally:
        conn.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bulk", "gremlin"])
    ap.add_argument("--csv-dir", default="data/neptune")
    ap.add_argument("--s3-prefix", default="team1/neptune",
                    help="Day 11 rule: s3://<bucket>/teamN/...")
    ap.add_argument("--drop-first", action="store_true",
                    help="gremlin mode: first delete THIS team's vertices only (team property)")
    a = ap.parse_args(argv)
    if a.mode == "bulk":
        bucket = settings.env("NEPTUNE_S3_BUCKET")
        if not bucket or not settings.env("NEPTUNE_LOAD_ROLE_ARN"):
            raise SystemExit("set NEPTUNE_S3_BUCKET and NEPTUNE_LOAD_ROLE_ARN (see .env.example)")
        source = upload_to_s3(a.csv_dir, bucket, a.s3_prefix)
        status = wait_for_load(start_bulk_load(source))
        return 0 if status["status"] == "LOAD_COMPLETED" else 1
    print(json.dumps(gremlin_load(a.csv_dir, drop_first=a.drop_first), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
