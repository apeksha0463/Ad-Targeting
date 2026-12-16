"""Exploratory data analysis: charts plus a markdown summary for the report.

Run from the project root, after prepare.py (and content_matrix.py, optional):
    python -m data_pipeline.eda
Output: reports/eda/eda_summary.md and one PNG per chart.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

# name: (group, meaning). Meanings come from the dataset card.
COLUMNS = {
    "clk": ("Label", "1 = the user clicked the ad, 0 = no click"),
    "userid": ("User", "Anonymous user ID"),
    "cms_segid": ("User", "Anonymous micro-group ID"),
    "cms_group_id": ("User", "Anonymous group ID"),
    "final_gender_code": ("User", "1 = male, 2 = female"),
    "age_level": ("User", "Age level (0-6)"),
    "pvalue_level": ("User", "Consumption grade: 1 low, 2 mid, 3 high (0 = unknown)"),
    "shopping_level": ("User", "Shopping depth: 1 shallow, 2 moderate, 3 deep"),
    "occupation": ("User", "1 = college student, 0 = not"),
    "new_user_class_level": ("User", "City level (tier); the only location-like field"),
    "adgroup_id": ("Ad", "Ad ID"),
    "cate_id": ("Ad", "Product category ID"),
    "campaign_id": ("Ad", "Campaign ID"),
    "customer": ("Ad", "Advertiser ID"),
    "brand": ("Ad", "Brand ID (0 = unknown or rare)"),
    "price": ("Ad", "Item price (scaled to 0-1 in this file)"),
    "pid": ("Context", "Scenario / ad slot (two values)"),
    "btag": ("Context", "Behaviour type of the record"),
    "btag_his": ("History", "Past behaviour types, oldest or newest first is not documented"),
    "cate_his": ("History", "Past categories the user interacted with (up to 50)"),
    "brand_his": ("History", "Past brands the user interacted with (up to 50)"),
    "row_id": ("Added", "Row number, used in prediction files"),
    "hist_len": ("Added", "Number of items in the user's history"),
    "cate_affinity": ("Added", "Weighted share of history matching the ad's category (0-1)"),
    "brand_affinity": ("Added", "Weighted share of history matching the ad's brand (0-1)"),
    "engagement_score": ("Added", "0.7*click + 0.2*cate_affinity + 0.1*brand_affinity"),
    "ad_text": ("Added", "Template sentence describing the ad"),
}
LIST_COLS = ["btag_his", "cate_his", "brand_his"]


def md_table(df, index=False):
    df = df.reset_index() if index else df
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def gini(counts):
    c = np.sort(np.asarray(counts, dtype=float))
    n = len(c)
    return float(2 * np.sum(np.arange(1, n + 1) * c) / (n * c.sum()) - (n + 1) / n)


class Report:
    def __init__(self, out):
        self.out, self.lines = Path(out), []
        self.out.mkdir(parents=True, exist_ok=True)

    def h(self, text, level=2):
        self.lines += ["", "#" * level + " " + text, ""]

    def p(self, text):
        self.lines += [text, ""]

    def table(self, df, index=False):
        self.lines += [md_table(df, index), ""]

    def fig(self, name, caption):
        plt.tight_layout()
        plt.savefig(self.out / name, dpi=130)
        plt.close()
        self.lines += [f"![{caption}]({name})", f"*{caption}*", ""]

    def save(self):
        (self.out / "eda_summary.md").write_text("\n".join(self.lines), encoding="utf-8")


def profile_chart(r, d, cols, name, caption):
    n = len(cols)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.6), squeeze=False)
    for ax, col in zip(axes[0], cols):
        g = d.groupby(col).clk.agg(["size", "mean"])
        ax.bar(g.index.astype(str), g["size"] / g["size"].sum() * 100, color="#4c78a8")
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("% of rows")
        ax2 = ax.twinx()
        ax2.plot(g.index.astype(str), g["mean"] * 100, color="#e45756", marker="o")
        ax2.set_ylabel("click rate %", color="#e45756")
        ax2.set_ylim(0, max(g["mean"].max() * 130, 1))
    r.fig(name, caption)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/day11")
    ap.add_argument("--out", default="reports/eda")
    ap.add_argument("--hist-sample", type=int, default=200_000,
                    help="rows used for history statistics (speed)")
    a = ap.parse_args()
    data = Path(a.data_dir)
    names = ("train", "valid" if (data / "valid.parquet").exists() else "val", "test")
    splits = {s: pd.read_parquet(data / f"{s}.parquet") for s in names}
    d = splits["train"]
    r = Report(a.out)
    r.h("Exploratory data analysis", 1)
    r.p("Dataset: TaobaoAd_x1 (Alibaba display-ad click log, 2017-05-06 to 2017-05-13). "
        "All figures use the training split unless stated otherwise.")

    # 1. overview
    r.h("1. Overview")
    ov = pd.DataFrame({
        "split": list(splits),
        "rows": [f"{len(s):,}" for s in splits.values()],
        "users": [f"{s.userid.nunique():,}" for s in splits.values()],
        "ads": [f"{s.adgroup_id.nunique():,}" for s in splits.values()],
        "click rate": [f"{s.clk.mean() * 100:.2f}%" for s in splits.values()]})
    r.table(ov)
    sf = data / "stats.json"
    if sf.exists():
        import json
        st = json.loads(sf.read_text())
        smp = st.get("sampling", st)
        frac = smp.get("user_fraction", smp.get("fraction"))
        samp = f"a random {frac * 100:g}% of users (seed {smp['seed']})"
    else:
        samp = "a random sample of users"
    r.p(f"The processed files have {d.shape[1]} columns: 21 original columns plus {d.shape[1] - 21} added by "
        f"our pipeline. The sample keeps all rows of {samp}. "
        "Train and validation come from days 1-7 and test is day 8.")

    # 2. column dictionary
    r.h("2. Columns")
    rows = []
    for col in d.columns:
        group, meaning = COLUMNS.get(col, ("", ""))
        if col in LIST_COLS:
            uniq = "list"
            rng = "length 0-" + str(int(d[col].map(len).max()))
        elif col == "ad_text":
            uniq, rng = f"{d[col].nunique():,}", "text"
        else:
            uniq = f"{d[col].nunique():,}"
            if pd.api.types.is_integer_dtype(d[col]):
                rng = f"{d[col].min():,} to {d[col].max():,}"
            else:
                rng = f"{d[col].min():.4g} to {d[col].max():.4g}"
        rows.append((col, group, str(d[col].dtype) if col not in LIST_COLS else "list of int",
                     uniq, rng, meaning))
    r.table(pd.DataFrame(rows, columns=["column", "group", "type", "unique", "range", "meaning"]))

    # 3. data quality
    r.h("3. Data quality")
    flat = [c for c in d.columns if c not in LIST_COLS]
    q = pd.DataFrame({"check": [
        "Missing values (any column)", "Exact duplicate rows", "Rows with empty history",
        "Rows with unknown brand (brand = 0)", "Rows with unknown city level (0)"],
        "result": [
            int(d[flat].isna().sum().sum()), int(d[flat].duplicated().sum()),
            f"{(d.hist_len == 0).mean() * 100:.2f}%",
            f"{(d.brand == 0).mean() * 100:.1f}%",
            f"{(d.new_user_class_level == 0).mean() * 100:.1f}%"]})
    r.table(q)
    r.p("Empty histories are stored as empty lists, not blanks, so they are not counted as "
        "missing values. Brand 0 is the dataset's marker for an unknown or rare brand, and "
        "city level 0 most likely means unknown (the dataset page does not say).")
    clean = int(d[flat].isna().sum().sum()) == 0 and int(d[flat].duplicated().sum()) == 0

    # 4. target
    r.h("4. Target: clicks")
    r.p(f"Only {d.clk.mean() * 100:.2f}% of impressions are clicked, so the classes are "
        "heavily imbalanced. A model that never predicts a click is "
        f"{(1 - d.clk.mean()) * 100:.1f}% accurate, which is why we report AUC and ranking "
        "metrics (NDCG@10, HitRate@10, MRR) instead of accuracy.")
    fig, ax = plt.subplots(figsize=(4, 3.2))
    vc = d.clk.value_counts().sort_index()
    ax.bar(["no click", "click"], vc.values, color=["#9aa5b1", "#e45756"])
    ax.set_ylabel("rows")
    r.fig("target.png", "Click versus no click in the training split")

    # 5. users
    r.h("5. Users and region")
    r.p("Bars show the share of rows; the red line shows the click rate in each group.")
    profile_chart(r, d, ["final_gender_code", "age_level", "pvalue_level"],
                  "users_a.png", "Gender, age level and consumption grade")
    profile_chart(r, d, ["shopping_level", "occupation", "new_user_class_level"],
                  "users_b.png", "Shopping depth, occupation and city level")
    per_user = d.drop_duplicates("userid")
    r.p(f"Region: the data has no country, province or city column. The closest field is "
        f"`new_user_class_level` (city level), with {per_user.new_user_class_level.nunique()} "
        "values. `cms_segid` and `cms_group_id` are anonymous micro-groups, not places. "
        "All users are Taobao shoppers, so they are presumably in China, but the file does "
        "not say.")
    city = d.groupby("new_user_class_level").agg(
        rows=("clk", "size"), users=("userid", "nunique"), click_rate=("clk", "mean"))
    city["click_rate"] = (city.click_rate * 100).round(2).astype(str) + "%"
    r.table(city, index=True)
    r.p(f"Users: {per_user.shape[0]:,}. "
        f"Female share {(per_user.final_gender_code == 2).mean() * 100:.1f}%, "
        f"college students {per_user.occupation.mean() * 100:.1f}%. "
        f"Rows per user: median {int(d.groupby('userid').size().median())}, "
        f"max {int(d.groupby('userid').size().max())}.")

    # 6. ads
    r.h("6. Ads")
    ads = d.drop_duplicates("adgroup_id")
    r.p(f"{len(ads):,} distinct ads, {ads.cate_id.nunique():,} categories, "
        f"{ads.brand.nunique():,} brands, {ads.campaign_id.nunique():,} campaigns and "
        f"{ads.customer.nunique():,} advertisers.")
    imp = d.groupby("adgroup_id").size().sort_values(ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].hist(ads.price, bins=40, color="#4c78a8")
    axes[0].set_yscale("log")
    axes[0].set(title="Ad price (scaled)", xlabel="price", ylabel="ads (log)")
    axes[1].hist(imp.values, bins=np.logspace(0, np.log10(imp.max() + 1), 40), color="#4c78a8")
    axes[1].set(xscale="log", yscale="log", title="Impressions per ad",
                xlabel="impressions", ylabel="ads")
    cs = np.cumsum(np.sort(imp.values)) / imp.sum()
    axes[2].plot(np.linspace(0, 1, len(cs)), cs, color="#e45756")
    axes[2].plot([0, 1], [0, 1], "--", color="gray")
    axes[2].set(title=f"Exposure inequality (Gini {gini(imp.values):.2f})",
                xlabel="share of ads (least to most shown)", ylabel="share of impressions")
    r.fig("ads.png", "Price, impressions per ad and exposure concentration")
    top10 = imp.head(max(1, int(len(imp) * 0.01))).sum() / imp.sum() * 100
    r.p(f"The top 1% of ads receive {top10:.1f}% of all impressions; the median ad has "
        f"{int(imp.median())} impressions. This long tail is the popularity-bias problem "
        "discussed in the Day 6 assignment.")
    cat = d.groupby("cate_id").agg(impressions=("clk", "size"), click_rate=("clk", "mean"))
    cat = cat.sort_values("impressions", ascending=False).head(10)
    cat["click_rate"] = (cat.click_rate * 100).round(2).astype(str) + "%"
    r.p("Ten most-shown categories:")
    r.table(cat, index=True)
    tier = pd.qcut(d.price, 4, labels=["budget", "lower-mid", "upper-mid", "premium"],
                   duplicates="drop")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    t = d.groupby(tier, observed=True).clk.mean() * 100
    axes[0].bar(t.index.astype(str), t.values, color="#4c78a8")
    axes[0].set(title="Click rate by price tier", ylabel="click rate %")
    axes[1].bar(["brand known", "brand unknown"],
                [d[d.brand != 0].clk.mean() * 100, d[d.brand == 0].clk.mean() * 100],
                color=["#4c78a8", "#9aa5b1"])
    axes[1].set(title="Click rate by brand status", ylabel="click rate %")
    r.fig("ads_ctr.png", "Click rate by price tier and by whether the brand is known")

    # 7. histories
    r.h("7. Behaviour history and engineered features")
    s = d.sample(min(len(d), a.hist_sample), random_state=0)
    bt = np.concatenate([np.asarray(x) for x in s.btag_his]) if len(s) else np.array([])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].hist(d.hist_len, bins=range(0, 52, 2), color="#4c78a8")
    axes[0].set(title="History length", xlabel="items in history", ylabel="rows")
    codes, cnt = np.unique(bt, return_counts=True)
    axes[1].bar(codes.astype(str), cnt / cnt.sum() * 100, color="#4c78a8")
    axes[1].set(title="Behaviour codes in histories", xlabel="btag code", ylabel="% of actions")
    b = pd.cut(d.hist_len, [-1, 0, 10, 20, 30, 40, 50])
    cr = d.groupby(b, observed=True).clk.mean() * 100
    axes[2].bar(cr.index.astype(str), cr.values, color="#4c78a8")
    axes[2].set(title="Click rate by history length", ylabel="click rate %")
    plt.setp(axes[2].get_xticklabels(), rotation=30)
    r.fig("history.png", "History length, behaviour codes and click rate by history length")
    r.p(f"Median history length is {int(d.hist_len.median())} (cap 50). "
        f"Behaviour code shares: " + ", ".join(
            f"{c} = {n / cnt.sum() * 100:.1f}%" for c, n in zip(codes, cnt)) +
        ". The dataset page does not say which code is view, cart, favourite or buy, so "
        "the weights in config.py are an assumption.")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, col in zip(axes, ["cate_affinity", "brand_affinity", "engagement_score"]):
        ax.hist(d[col], bins=40, color="#4c78a8")
        ax.set(title=col, yscale="log", ylabel="rows (log)")
    r.fig("scores.png", "Distributions of the engineered affinity and engagement scores")
    eng = d.groupby("clk")[["cate_affinity", "brand_affinity"]].mean().round(4)
    eng.index = ["no click", "click"][: len(eng)]
    eng.index.name = "outcome"
    r.p("Average history match by outcome (a higher value for clicks means the history "
        "carries signal):")
    r.table(eng, index=True)

    # 8. time
    r.h("8. Time")
    r.p("The source logs have a Unix timestamp for every impression (for example 1494032110 = "
        "2017-05-06 08:55:10 Beijing time), covering 2017-05-06 to 2017-05-13. The TaobaoAd_x1 "
        "file does not include that column. The only time information is the split: days 1-7 "
        "are train and validation, day 8 is test. Validation is the LAST 10% of days 1-7 in "
        "file order (event_idx), so train.max < val.min < test.min.")
    drift = pd.DataFrame({"split": list(splits), "click rate": [
        f"{s.clk.mean() * 100:.2f}%" for s in splits.values()], "mean history length": [
        f"{s.hist_len.mean():.1f}" for s in splits.values()]})
    r.table(drift)

    # 9. content matrix
    r.h("9. Content-based matrix")
    mp = data / "content_matrix.npz"
    if mp.exists():
        X = sp.load_npz(mp).tocsr()
        ids = pd.read_parquet(data / "content_matrix_ads.parquet").adgroup_id.to_numpy()
        per_row = np.diff(X.indptr)
        per_feat = np.bincount(X.indices, minlength=X.shape[1])
        density = X.nnz / (X.shape[0] * X.shape[1]) * 100
        r.p(f"Each ad is a sparse vector over content features (category, known brand, "
            f"price tier). Matrix shape: {X.shape[0]:,} ads x {X.shape[1]:,} features, "
            f"{X.nnz:,} non-zero entries ({density:.4f}% filled). Rows are normalised to "
            "unit length, so a dot product between two ads is their cosine similarity.")
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        vals, c = np.unique(per_row, return_counts=True)
        axes[0].bar(vals.astype(str), c, color="#4c78a8")
        axes[0].set(title="Features per ad", xlabel="non-zero features", ylabel="ads")
        axes[1].hist(per_feat[per_feat > 0], bins=np.logspace(
            0, np.log10(per_feat.max() + 1), 40), color="#4c78a8")
        axes[1].set(xscale="log", yscale="log", title="Ads per feature",
                    xlabel="ads sharing the feature", ylabel="features")
        r.fig("content_matrix.png", "Sparsity of the content matrix")
        r.p(f"The largest feature is shared by {per_feat.max():,} ads and "
            f"{int((per_feat == 1).sum()):,} features belong to a single ad. Ads with an "
            "unknown brand have one fewer feature than ads with a known brand.")
        attrs = d.drop_duplicates("adgroup_id").set_index("adgroup_id")[
            ["cate_id", "brand", "price"]]
        i = int(np.argmax(per_row == per_row.max()))
        sims = np.asarray((X @ X[i].T).todense()).ravel()
        top = np.argsort(-sims)[:6]
        ex = attrs.loc[ids[top]].reset_index()
        ex.insert(1, "cosine", [f"{sims[j]:.3f}" for j in top])
        ex["price"] = ex.price.round(4)
        r.p(f"Example: the five ads most similar to ad {ids[i]} (first row is the ad itself):")
        r.table(ex)
        r.p("What it can and cannot do: the matrix describes ads only, so it works for a "
            "brand-new ad whose category, brand and price are known. It cannot tell apart ads "
            "that share category, brand and price tier, and it says nothing about users until "
            "it is combined with a user's history.")
    else:
        r.p("Content matrix not found. Run `python -m data_pipeline.content_matrix` first, "
            "then rerun this script.")

    # 10. takeaways
    r.h("10. Key findings")
    r.p(f"- Clicks are rare ({d.clk.mean() * 100:.2f}%), so use ranking metrics, not accuracy.\n"
        f"- Exposure is concentrated: the top 1% of ads get {top10:.1f}% of impressions "
        f"(Gini {gini(imp.values):.2f}).\n"
        f"- {(d.brand == 0).mean() * 100:.1f}% of rows have an unknown brand.\n"
        "- There is no timestamp and no region column in this version of the data.\n"
        + ("- The data is clean: no missing values and no duplicate rows were found."
           if clean else "- Missing values or duplicate rows were found; see section 3."))
    r.save()
    print("Wrote", Path(a.out) / "eda_summary.md")


if __name__ == "__main__":
    main()