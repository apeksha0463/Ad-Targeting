"""MostPop smoke baseline on the Day 11 validation split (Cornac).

    python -m models.mostpop_smoke [--data-dir data/day11] [--max-users 5000]

Fits cornac.models.MostPop on train and logs ranking metrics on val to
reports/day11_mostpop_val.json (and the console log).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from models import cornac_data

LOGGER = logging.getLogger("models.mostpop_smoke")


def run(train, val, test, k=10, seed=42):
    import cornac
    from cornac.eval_methods.base_method import ranking_eval
    from cornac.metrics import AUC, NDCG, Precision, Recall

    bm = cornac_data.base_method(train, val, test, seed=seed)
    model = cornac.models.MostPop()
    t0 = time.time()
    model.fit(bm.train_set)
    metrics = [Recall(k=k), NDCG(k=k), Precision(k=k), AUC()]
    avg, _ = ranking_eval(model, metrics, bm.train_set, bm.val_set,
                          rating_threshold=cornac_data.RATING_THRESHOLD,
                          exclude_unknowns=True)
    return {
        "model": "MostPop (cornac)",
        "split": "val",
        "k": k,
        "metrics": {m.name: round(float(v), 6) for m, v in zip(metrics, avg)},
        "train_users": bm.train_set.num_users,
        "train_items": bm.train_set.num_items,
        "val_users_evaluated": len(set(bm.val_set.uir_tuple[0])),
        "cold_val_items_excluded": len(cornac_data.cold_items(train, val)),
        "seconds": round(time.time() - t0, 2),
        "seed": seed,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/day11")
    ap.add_argument("--out", default="reports/day11_mostpop_val.json")
    ap.add_argument("--max-users", type=int, default=None)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    res = run(*cornac_data.load_uir(a.data_dir, a.max_users, a.seed), k=a.k, seed=a.seed)
    res["data_dir"] = a.data_dir
    LOGGER.info("MostPop val baseline: %s", json.dumps(res["metrics"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    LOGGER.info("wrote %s", a.out)
    return res


if __name__ == "__main__":
    main()
