# retrieval/

| file | purpose |
|---|---|
| `opensearch_mapping.json` | index `team1_ads`: BM25 `ad_text` + 64-d `embedding` (HNSW, cosine) + metadata |
| `ingest_opensearch.py` | creates the index and bulk-ingests `data/day11/ads.parquet` (train ads; `--include-cold` adds cold ads) |
| `verify_opensearch.py` | live proof: `_count`, one hybrid BM25 + k-NN query; the probe ad must be the top hit and the median `took` must be < 20 ms |
| `neptune_export.py` | **train-only** vertex/edge CSVs (Neptune Gremlin bulk format) + `manifest.json` |
| `neptune_loader.py` | `bulk`: S3 upload + Neptune `/loader`; `gremlin`: batched inserts (local Gremlin Server or small Neptune loads) |
| `verify_neptune.py` | live proof: `g.V().count()`, `g.E().count()` vs the manifest, one `user->ad->category` `.path()`, 0 cold/val/test-only vertices |
| `settings.py` | reads `.env` (OpenSearch basic auth or SigV4, Neptune IAM SigV4) |

Amazon Neptune bulk load:

```
# .env: NEPTUNE_ENDPOINT=<cluster>.neptune.amazonaws.com NEPTUNE_IAM_AUTH=true
#       NEPTUNE_S3_BUCKET=<bucket> NEPTUNE_LOAD_ROLE_ARN=arn:aws:iam::<acct>:role/<role>
python -m retrieval.neptune_export
python -m retrieval.neptune_loader bulk
python -m retrieval.verify_neptune
```

Tested locally against OpenSearch 2.17.1 and Gremlin Server 3.7.2 (`docker compose up -d`):
`RUN_LIVE_RETRIEVAL=1 pytest tests/test_retrieval.py`.
