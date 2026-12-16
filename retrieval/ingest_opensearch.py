"""Create the OpenSearch ad index and bulk-ingest the ad catalog.

    python -m retrieval.ingest_opensearch [--ads data/day11/ads.parquet] [--recreate]

By default only ads seen in train are indexed (the warm catalog). Use
--include-cold to also index cold ads by their metadata, text and embedding
(no click data: their exposure counts are 0).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import settings

MAPPING = Path(__file__).with_name("opensearch_mapping.json")


def ad_docs(ads, index):
    for r in ads.itertuples(index=False):
        yield {
            "_index": index,
            "_id": str(r.adgroup_id),
            "_source": {
                "adgroup_id": str(r.adgroup_id), "cate_id": str(r.cate_id),
                "campaign_id": str(r.campaign_id), "customer": str(r.customer),
                "brand": str(r.brand), "price": float(r.price), "price_tier": r.price_tier,
                "ad_text": r.ad_text, "train_impressions": int(r.train_impressions),
                "train_clicks": int(r.train_clicks), "in_train": bool(r.in_train),
                "embedding": [float(x) for x in r.embedding],
            },
        }


def create_index(client, index, recreate=False):
    body = json.loads(MAPPING.read_text())
    if client.indices.exists(index=index):
        if not recreate:
            return False
        client.indices.delete(index=index)
    client.indices.create(index=index, body=body)
    return True


def ingest(client, ads, index, chunk_size=2000):
    from opensearchpy import helpers

    ok, errors = helpers.bulk(client, ad_docs(ads, index), chunk_size=chunk_size,
                              request_timeout=120, raise_on_error=False)
    client.indices.refresh(index=index)
    return ok, errors


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ads", default="data/day11/ads.parquet")
    ap.add_argument("--index", default=settings.opensearch_index())
    ap.add_argument("--recreate", action="store_true", help="drop and recreate the index")
    ap.add_argument("--include-cold", action="store_true")
    a = ap.parse_args(argv)

    ads = pd.read_parquet(a.ads)
    if not a.include_cold:
        ads = ads[ads.in_train]
    client = settings.opensearch_client()
    created = create_index(client, a.index, a.recreate)
    ok, errors = ingest(client, ads, a.index)
    count = client.count(index=a.index)["count"]
    print(json.dumps({"index": a.index, "created": created, "docs_sent": len(ads),
                      "indexed": ok, "errors": len(errors), "_count": count}, indent=2))
    return 0 if not errors and count >= len(ads) else 1


if __name__ == "__main__":
    raise SystemExit(main())
