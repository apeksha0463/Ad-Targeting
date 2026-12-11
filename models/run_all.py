"""CLI runner to train, tune, evaluate, and report all ranking models across seeds."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from evaluation.ablation import to_markdown
from models import baselines, cf, coldstart, common, fm

LOGGER = logging.getLogger("models.run_all")

BASELINE_AUC = 0.5397
BASELINE_GAUC = 0.5202

METRIC_ORDER: tuple[str, ...] = (
    "AUC",
    "LogLoss",
    "GAUC",
    "NDCG@5",
    "Recall@5",
    "NDCG@10",
    "Recall@10",
    "HitRate@10",
    "MRR",
)

VARIANT_ORDER: tuple[str, ...] = (
    "mostpop",
    "tfidf",
    "itemknn",
    "userknn",
    "svd",
    "fm",
    "coldstart",
)


def _summarize_runs(per_seed_rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build numeric mean/std CSV DataFrame and formatted mean ± std Markdown DataFrame."""
    raw_df = pd.DataFrame(per_seed_rows)
    variants = [v for v in VARIANT_ORDER if v in set(raw_df["variant"])]
    variants += [v for v in sorted(raw_df["variant"].unique()) if v not in variants]

    csv_records: list[dict[str, Any]] = []
    md_records: list[dict[str, Any]] = []

    for variant in variants:
        sub = raw_df[raw_df["variant"] == variant]
        n_seeds = int(len(sub))
        csv_row: dict[str, Any] = {"variant": variant, "seeds": n_seeds}
        md_row: dict[str, Any] = {"variant": variant, "seeds": n_seeds}

        for col in METRIC_ORDER:
            vals = sub[col].to_numpy(dtype=float)
            finite_vals = vals[np.isfinite(vals)]
            if len(finite_vals) == 0:
                mean_v, std_v = np.nan, np.nan
                md_str = "nan"
            else:
                mean_v = float(np.mean(finite_vals))
                std_v = float(np.std(finite_vals, ddof=1)) if len(finite_vals) > 1 else 0.0
                md_str = f"{mean_v:.4f}" + (f" ± {std_v:.4f}" if len(finite_vals) > 1 else "")
            csv_row[f"{col}_mean"] = mean_v
            csv_row[f"{col}_std"] = std_v
            md_row[col] = md_str

        csv_row["delta_AUC_vs_baseline"] = (
            csv_row["AUC_mean"] - BASELINE_AUC if np.isfinite(csv_row["AUC_mean"]) else np.nan
        )
        csv_row["delta_GAUC_vs_baseline"] = (
            csv_row["GAUC_mean"] - BASELINE_GAUC if np.isfinite(csv_row["GAUC_mean"]) else np.nan
        )
        md_row["ΔAUC"] = f"{csv_row['delta_AUC_vs_baseline']:+.4f}"
        md_row["ΔGAUC"] = f"{csv_row['delta_GAUC_vs_baseline']:+.4f}"

        csv_records.append(csv_row)
        md_records.append(md_row)

    return pd.DataFrame(csv_records), pd.DataFrame(md_records)


def _format_coldstart_markdown(subset_rows: list[dict[str, Any]]) -> str:
    """Format cold-start subset breakdown across seeds into a markdown table."""
    if not subset_rows:
        return ""
    df = pd.DataFrame(subset_rows)
    records = []
    for subset in ["all_test", "new_ad_rows", "new_user_rows", "both_cold_rows", "warm_rows"]:
        sub = df[df["subset"] == subset]
        if sub.empty:
            continue
        n_rows = int(sub["rows"].iloc[0])
        auc_mean = float(sub["AUC"].mean()) if "AUC" in sub else np.nan
        gauc_mean = float(sub["GAUC"].mean()) if "GAUC" in sub else np.nan
        ndcg10 = float(sub["NDCG@10"].mean()) if "NDCG@10" in sub else np.nan
        rec10 = float(sub["Recall@10"].mean()) if "Recall@10" in sub else np.nan
        hr10 = float(sub["HitRate@10"].mean()) if "HitRate@10" in sub else np.nan
        records.append(
            {
                "subset": subset,
                "test_rows": n_rows,
                "share": f"{100.0 * n_rows / float(df[df['subset'] == 'all_test']['rows'].iloc[0]):.2f}%",
                "AUC": f"{auc_mean:.4f}" if np.isfinite(auc_mean) else "nan",
                "GAUC": f"{gauc_mean:.4f}" if np.isfinite(gauc_mean) else "nan",
                "NDCG@10": f"{ndcg10:.4f}" if np.isfinite(ndcg10) else "nan",
                "Recall@10": f"{rec10:.4f}" if np.isfinite(rec10) else "nan",
                "HitRate@10": f"{hr10:.4f}" if np.isfinite(hr10) else "nan",
            }
        )
    return to_markdown(pd.DataFrame(records))


def _write_reports(
    per_seed_rows: list[dict[str, Any]],
    coldstart_subset_rows: list[dict[str, Any]],
    seeds: Sequence[int],
    reports_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize metrics and write reports/model_results.{csv,md}."""
    csv_table, md_table = _summarize_runs(per_seed_rows)

    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "model_results.csv"
    md_path = out_dir / "model_results.md"

    csv_table.to_csv(csv_path, index=False)

    md_sections = [
        "# Ranking Model Results",
        "",
        f"Seeds: {', '.join(map(str, seeds))} | Reference baseline: AUC={BASELINE_AUC:.4f}, GAUC={BASELINE_GAUC:.4f}",
        "",
        "Note: `AUC`, `LogLoss`, `GAUC`, `NDCG@5`, `Recall@5`, `NDCG@10`, `Recall@10`, and `MRR` are computed via `evaluation/metrics.py`; `HitRate@10` is computed in `models/common.py` (`hit_rate_at_k`).",
        "",
        to_markdown(md_table),
    ]
    cs_md = _format_coldstart_markdown(coldstart_subset_rows)
    if cs_md:
        md_sections.extend(
            [
                "",
                "## Cold-Start Test Subset Breakdown (`coldstart` model)",
                "",
                cs_md,
            ]
        )

    md_text = "\n".join(md_sections) + "\n"
    md_path.write_text(md_text, encoding="utf-8")
    LOGGER.info("Saved %s and %s", csv_path, md_path)
    print(md_text)
    return csv_table, md_table


def summarize_from_predictions(
    seeds: Sequence[int] = (42, 43, 44),
    data_dir: str | Path = common.DEFAULT_DATA_DIR,
    pred_dir: str | Path = common.DEFAULT_PRED_DIR,
    ckpt_dir: str | Path = common.DEFAULT_CKPT_DIR,
    reports_dir: str | Path = common.DEFAULT_REPORTS_DIR,
    variants: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate existing predictions/<variant>__seed<N>.csv files without retraining."""
    common.setup_logging()
    selected = [v for v in VARIANT_ORDER if variants is None or v in variants]
    test_df = common.load_split("test", data_dir=data_dir, columns=["row_id", "userid", "adgroup_id", "clk"])

    per_seed_rows: list[dict[str, Any]] = []
    coldstart_subset_rows: list[dict[str, Any]] = []

    for seed in seeds:
        for variant in selected:
            pred_path = Path(pred_dir) / f"{variant}__seed{seed}.csv"
            if not pred_path.exists():
                raise FileNotFoundError(f"Missing prediction file: {pred_path}")
            pred = pd.read_csv(pred_path)
            if pred["row_id"].duplicated().any() or set(pred["row_id"]) != set(test_df["row_id"]):
                raise ValueError(f"{pred_path.name}: row_id must cover each test row exactly once")
            merged = test_df.merge(pred[["row_id", "score"]], on="row_id", how="inner")
            scores = merged["score"].to_numpy(dtype=np.float64)
            metrics = common.evaluate_predictions(merged, scores, seed=seed)
            per_seed_rows.append({"variant": variant, "seed": seed, **metrics})

            if variant == "coldstart":
                ckpt_path = Path(ckpt_dir) / f"coldstart_seed{seed}.pkl"
                if ckpt_path.exists():
                    cs = common.load_checkpoint(ckpt_path.name, ckpt_dir=ckpt_dir)
                    subsets = coldstart.evaluate_coldstart_subsets(cs, merged, scores, seed=seed)
                else:
                    train_ids = common.load_split("train", data_dir=data_dir, columns=["userid", "adgroup_id"])
                    cs_stub = coldstart.ColdStartModel(
                        global_ctr=0.0,
                        seen_users=set(int(u) for u in train_ids["userid"].unique()),
                        seen_ads=set(int(a) for a in train_ids["adgroup_id"].unique()),
                        ad_ctr={},
                        user_ctr={},
                        age_gender_ctr={},
                        cms_seg_ctr={},
                        age_gender_ad_ctr={},
                        age_gender_cate_ctr={},
                        price_tier_ctr={},
                        price_edges=np.array([]),
                        known_ad_ctrs=np.array([]),
                        known_ad_tiers=np.array([]),
                        known_content_mat=None,  # type: ignore[arg-type]
                        cate_vocab={},
                        brand_vocab={},
                        camp_vocab={},
                    )
                    subsets = coldstart.evaluate_coldstart_subsets(cs_stub, merged, scores, seed=seed)
                for s_name, s_metrics in subsets.items():
                    coldstart_subset_rows.append({"seed": seed, "subset": s_name, **s_metrics})

    return _write_reports(per_seed_rows, coldstart_subset_rows, seeds=seeds, reports_dir=reports_dir)


def run_all(
    seeds: Sequence[int] = (42, 43, 44),
    data_dir: str | Path = common.DEFAULT_DATA_DIR,
    pred_dir: str | Path = common.DEFAULT_PRED_DIR,
    ckpt_dir: str | Path = common.DEFAULT_CKPT_DIR,
    reports_dir: str | Path = common.DEFAULT_REPORTS_DIR,
    variants: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all selected ranking variants across seeds and save results tables."""
    common.setup_logging()
    selected = set(variants) if variants is not None else set(VARIANT_ORDER)
    LOGGER.info("Loading processed splits from %s...", data_dir)
    train_df, valid_df, test_df = common.load_splits(data_dir=data_dir)

    per_seed_rows: list[dict[str, Any]] = []
    coldstart_subset_rows: list[dict[str, Any]] = []

    def _record(variant: str, seed: int, scores: np.ndarray) -> None:
        common.save_predictions(
            pd.DataFrame({"row_id": test_df["row_id"], "score": scores}),
            variant=variant,
            seed=seed,
            pred_dir=pred_dir,
        )
        metrics = common.evaluate_predictions(test_df, scores, seed=seed)
        per_seed_rows.append({"variant": variant, "seed": seed, **metrics})
        LOGGER.info(
            "[%s | seed=%d] AUC=%.4f GAUC=%.4f NDCG@10=%.4f Recall@10=%.4f",
            variant,
            seed,
            metrics["AUC"],
            metrics["GAUC"],
            metrics["NDCG@10"],
            metrics["Recall@10"],
        )

    for seed in seeds:
        LOGGER.info("=== Running seed %d ===", seed)
        common.set_seed(seed)

        if "mostpop" in selected:
            mp = baselines.fit_mostpop(train_df, valid_df=valid_df)
            common.save_checkpoint(mp, f"mostpop_seed{seed}.pkl", ckpt_dir=ckpt_dir)
            _record("mostpop", seed, mp.predict(test_df))

        if "tfidf" in selected:
            tf = baselines.fit_tfidf(train_df, valid_df=valid_df)
            common.save_checkpoint(tf, f"tfidf_seed{seed}.pkl", ckpt_dir=ckpt_dir)
            _record("tfidf", seed, tf.predict(test_df))

        if "itemknn" in selected:
            ik = cf.fit_itemknn(train_df, valid_df=valid_df, seed=seed)
            common.save_checkpoint(ik, f"itemknn_seed{seed}.pkl", ckpt_dir=ckpt_dir)
            _record("itemknn", seed, ik.predict(test_df))

        if "userknn" in selected:
            uk = cf.fit_userknn(train_df, valid_df=valid_df, seed=seed)
            common.save_checkpoint(uk, f"userknn_seed{seed}.pkl", ckpt_dir=ckpt_dir)
            _record("userknn", seed, uk.predict(test_df))

        if "svd" in selected:
            sv = cf.fit_svd(train_df, valid_df=valid_df, seed=seed)
            common.save_checkpoint(sv, f"svd_seed{seed}.pkl", ckpt_dir=ckpt_dir)
            _record("svd", seed, sv.predict(test_df))

        if "fm" in selected:
            fm_runner = fm.train_fm(train_df, valid_df=valid_df, seed=seed)
            fm_runner.save(f"fm_seed{seed}.pt", ckpt_dir=ckpt_dir)
            _record("fm", seed, fm_runner.predict(test_df))

        if "coldstart" in selected:
            cs = coldstart.fit_coldstart(train_df)
            common.save_checkpoint(cs, f"coldstart_seed{seed}.pkl", ckpt_dir=ckpt_dir)
            cs_scores = cs.predict(test_df)
            _record("coldstart", seed, cs_scores)
            subsets = coldstart.evaluate_coldstart_subsets(cs, test_df, cs_scores, seed=seed)
            for s_name, s_metrics in subsets.items():
                coldstart_subset_rows.append({"seed": seed, "subset": s_name, **s_metrics})

    return _write_reports(per_seed_rows, coldstart_subset_rows, seeds=seeds, reports_dir=reports_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate all ranking models across seeds.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--variants", type=str, nargs="*", default=None)
    ap.add_argument(
        "--from-predictions",
        action="store_true",
        help="Re-evaluate existing predictions/<variant>__seed<N>.csv files without retraining.",
    )
    args = ap.parse_args()
    if args.from_predictions:
        summarize_from_predictions(seeds=args.seeds, variants=args.variants)
    else:
        run_all(seeds=args.seeds, variants=args.variants)


if __name__ == "__main__":
    main()
