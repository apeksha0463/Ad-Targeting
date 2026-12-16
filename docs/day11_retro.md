# Day 11 retro: Ad Targeting Capstone Project

Written up on Day 13 after the full-data rebuild; facts are from the capstone build log
(`data/day11/stats.json`, `docs/day11_data_report.md`).

## 1. Biggest data surprise
- **No timestamps.** TaobaoAd_x1 drops the source log's Unix time, so "chronological" can only mean
  day 8 (test) after days 1–7, with file order (`event_idx`) as the time proxy inside days 1–7.
- **1,162 exact duplicate rows** in the raw 5% sample (928 in days 1–7, 234 on day 8). The first
  pipeline's EDA reported 0 because it checked after parsing histories into lists.
- **Cold start is large:** 18.47% of test rows (28,386) are ads never shown in training, and
  3,451 of 18,413 test users have no training impressions.
- **Clicks are rare and drift:** CTR is 5.21% in train but 4.94% in validation.

## 2. Hardest AWS / code blocker
- Local Neptune stand-in: Gremlin Server stores numeric ids by default, so string `~id`s such
  as `T1_U_101` were rejected until the TinkerGraph id manager was set to `ANY`
  (`retrieval/local/tinkergraph.properties`).
- `gremlinpython` 3.8 sends steps a 3.7 server (Neptune 1.3/1.4) doesn't know (`discard()`):
  pinned to `>=3.7,<3.8`.
- Inside Jupyter, gremlinpython needs `call_from_event_loop=True` (an event loop is already running).
- The dataset host (huggingface.co and its file CDN `us.aws.cdn.hf.co`) had to be allowed in the
  build environment.

## 3. Guardrail that saved us
- `verify_day11.py` (21 checks: 0 null IDs, `train.max < val.min < test.min`, cold ads absent from
  train, warm + cold = split) passes on the full data.
- The Day 11 namespace rules: every Neptune `~id` is `T1_<ENTITY>_<ID>`, every vertex carries
  `team=team1`, and `neptune_loader.drop_team` only deletes our own vertices (a test proves another
  team's vertex survives). The first version would have run `g.V().drop()` on the shared cluster.

## 4. Day 12 first-hour action
Run Stage 1 on the full data: OpenSearch RRF + Neptune graph candidates for every test user with a
click, and measure Recall@100 and p95 latency per channel (`python -m retrieval.stage1`).
