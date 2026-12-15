"""Ad Targeting Streamlit app (lightweight: streamlit + pandas + pyarrow + numpy).

    streamlit run app/streamlit_app.py

* loads the ad catalog once via @st.cache_data (ui_data/: 150 real test users)
* ranks each user's candidate ads with the MostPop prior, then reranks them
  with IPS (clipped propensities), novelty, MMR diversity and advertiser caps
* explains every ad, collects Relevant / Not relevant feedback and logs every
  list shown (logs/exposure.jsonl) and every click on a feedback button
  (logs/feedback.jsonl)
* shows the bias audit and the policy trade-off analysis
* "Live retrieval" tab: BM25 / k-NN / RRF candidates from OpenSearch and
  2-hop / 3-hop / cold-start graph candidates from Neptune, local or AWS
  (connection details come from .env, see .env.example)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reranking.contract import CONTRACT_VERSION  # noqa: E402
from reranking.explain import log_event, reasons  # noqa: E402
from reranking.policies import Policy, rerank_frame  # noqa: E402
from reranking.reranker import load_propensities  # noqa: E402

UI_DATA = ROOT / "ui_data"
LOG_DIR = Path(os.environ.get("AD_APP_LOG_DIR", ROOT / "logs"))
CATALOG_COLS = ["adgroup_id", "cate_id", "campaign_id", "customer", "brand", "price", "ad_text"]
PRESETS = {
    "Model order": Policy("baseline"),
    "Diverse (MMR)": Policy("mmr", lam=0.5),
    "Fair to advertisers": Policy("cap", cap=1),
    "Debias exposure (IPS)": Policy("ips", beta=0.5),
    "Balanced": Policy("combined", beta=0.25, gamma=0.1, lam=0.7, cap=2),
}


@st.cache_data(show_spinner="Loading ad catalog...")
def load_catalog(data_dir: str = str(UI_DATA)) -> pd.DataFrame:
    """Ad catalog: metadata + text from the UI subset, train exposure, propensity."""
    d = Path(data_dir)
    rows = pd.read_parquet(d / "ui_test_subset.parquet")
    meta = rows.drop_duplicates("adgroup_id")[CATALOG_COLS]
    exp = pd.read_parquet(d / "ad_exposure.parquet")
    cat = meta.merge(exp, on="adgroup_id", how="left")
    cat[["train_impressions", "train_clicks"]] = (
        cat[["train_impressions", "train_clicks"]].fillna(0).astype("int64"))
    cat["in_train"] = cat.train_impressions > 0
    props, default = load_propensities()
    cat["propensity"] = cat.adgroup_id.map(props).fillna(default)
    return cat.reset_index(drop=True)


@st.cache_data
def load_test_rows(data_dir: str = str(UI_DATA)) -> pd.DataFrame:
    cols = ["row_id", "userid", "adgroup_id", "clk", "pid", "age_level", "final_gender_code",
            "hist_len", "cate_his", "brand_his"]
    return pd.read_parquet(Path(data_dir) / "ui_test_subset.parquet", columns=cols)


@st.cache_data
def exposure_totals(data_dir: str = str(UI_DATA)):
    exp = pd.read_parquet(Path(data_dir) / "ad_exposure.parquet")
    tot = float(exp.train_impressions.sum())
    return float(exp.train_clicks.sum() / tot), tot, int(len(exp))


def mostpop_score(cat: pd.DataFrame, prior: float, alpha: float = 20.0) -> pd.Series:
    """Smoothed train CTR (unseen ads fall back to the global CTR)."""
    return (cat.train_clicks + alpha * prior) / (cat.train_impressions + alpha)


def sidebar(counts):
    with st.sidebar:
        user = st.selectbox("User (most candidate ads first)", counts.index.tolist(),
                            format_func=lambda u: f"{u}  ({counts[u]} ads)", key="user")
        k = st.slider("Top k", 1, 20, 10, key="k")
        preset = st.radio("Reranking preset", list(PRESETS), key="preset")
        p = PRESETS[preset]
        with st.expander("Fine-tune"):
            beta = st.slider("IPS strength (beta)", 0.0, 1.0, p.beta, 0.05, key=f"b_{preset}")
            gamma = st.slider("Novelty weight", 0.0, 1.0, p.gamma, 0.05, key=f"g_{preset}")
            lam = st.slider("MMR relevance weight (1 = off)", 0.0, 1.0, p.lam, 0.05, key=f"l_{preset}")
            cap = st.slider("Max ads per advertiser (0 = off)", 0, 5, p.cap, key=f"c_{preset}")
    return user, k, Policy(preset, beta, gamma, lam, cap)


def recommend_tab(catalog, rows, user, k, policy):
    g_ctr, total, n_ads = exposure_totals()
    urows = rows[rows.userid == user]
    cand = (urows.groupby("adgroup_id", as_index=False).clk.max()
            .merge(catalog, on="adgroup_id", how="left"))
    cand["score"] = mostpop_score(cand, g_ctr)
    base = rerank_frame(cand, Policy("baseline"), len(cand), total, n_ads)
    base_rank = {a: i + 1 for i, a in enumerate(base.adgroup_id)}
    top = rerank_frame(cand, policy, k, total, n_ads)

    last = urows.sort_values("row_id").iloc[-1]
    cate_hist, brand_hist = list(last.cate_his), list(last.brand_his)
    profile = f"age level {last.age_level}, {'female' if last.final_gender_code == 2 else 'male'}, {last.hist_len} past actions"
    st.subheader(f"Top {len(top)} ads for user {user}")
    st.caption(f"{profile} · {len(cand)} candidate ads · policy: {policy.name} "
               f"(IPS {policy.beta}, novelty {policy.gamma}, MMR {policy.lam}, cap {policy.cap or 'off'})")

    key = (int(user), policy, k)
    if st.session_state.get("last_exposure") != key:
        log_event(LOG_DIR, "exposure", {"userid": int(user), "policy": policy.__dict__, "k": k,
                                        "ads": [int(a) for a in top.adgroup_id]})
        st.session_state["last_exposure"] = key

    a, b, c = st.columns(3)
    a.metric("Logged clicks in top k", f"{int(top.clk.sum())} of {int(cand.clk.sum())}")
    b.metric("Advertisers in list", top.customer.nunique())
    c.metric("Categories in list", top.cate_id.nunique())

    for i, r in enumerate(top.itertuples()):
        with st.container(border=True):
            left, right = st.columns([5, 2])
            why = reasons(r._asdict(), base_rank[r.adgroup_id], i + 1, cate_hist, brand_hist, g_ctr)
            left.markdown(f"**{i + 1}. Ad {r.adgroup_id}** · {r.ad_text}" +
                          ("  ·  :blue[clicked in log]" if r.clk else ""))
            left.caption(" · ".join(why))
            fb = None
            if right.button("Relevant", key=f"up_{user}_{r.adgroup_id}"):
                fb = 1
            if right.button("Not relevant", key=f"down_{user}_{r.adgroup_id}"):
                fb = -1
            if fb is not None:
                log_event(LOG_DIR, "feedback", {"userid": int(user), "adgroup_id": int(r.adgroup_id),
                                                "rank": i + 1, "feedback": fb, "policy": policy.name})
                right.success("Saved")

    st.dataframe(top[["adgroup_id", "score", "propensity", "novelty", "rel", "cate_id",
                      "customer", "in_train", "clk"]], width="stretch", hide_index=True)


@st.cache_data(ttl=60, show_spinner="Checking OpenSearch and Neptune...")
def service_status(index, settings_fingerprint):
    from retrieval import live
    return live.opensearch_status(index), live.neptune_status()


def _status_line(st_obj, s):
    extra = {"OpenSearch": f"{s.get('docs', 0):,} docs in '{s.get('index')}'",
             "Neptune": f"{s.get('vertices', 0):,} vertices, {s.get('cold_ads', 0):,} cold-start ads"}
    if s["ok"]:
        st_obj.success(f"{s['service']} ({s['mode']} mode): connected · {extra[s['service']]}")
    else:
        st_obj.warning(f"{s['service']} ({s['mode']} mode): {s['detail']}")


def live_tab(rows, user):
    try:
        from retrieval import live, settings
    except ImportError as e:
        st.info(f"Live retrieval needs opensearch-py and gremlinpython ({e}).")
        return
    st.markdown("Stage 1 candidate generation. Connection settings come from `.env` "
                "(`OPENSEARCH_MODE` / `NEPTUNE_MODE` = `local` or `aws`; see `.env.example`).")
    index = st.text_input("OpenSearch index", settings.opensearch_index(), key="os_index")
    if st.button("Recheck connections (re-reads .env)", key="recheck"):
        settings.reload_env()
        service_status.clear()
    os_s, nep_s = service_status(index, settings.fingerprint())
    _status_line(st, os_s)
    _status_line(st, nep_s)

    last = rows[rows.userid == user].sort_values("row_id").iloc[-1]
    st.subheader(f"OpenSearch candidates for user {user}")
    if os_s["ok"]:
        try:
            res = live.user_candidates(list(last.cate_his), list(last.brand_his), index=index, k=10)
            st.caption(f"Query from history: \"{res['query_text']}\" · BM25 + k-NN in {res['took_ms']} ms"
                       + ("" if res["has_vector"] else " · no vector (no history categories in index)"))
            cols = st.columns(3)
            for col, m, title in zip(cols, ("bm25", "knn", "rrf"), ("BM25", "Vector (k-NN)", "Hybrid (RRF)")):
                col.markdown(f"**{title}**")
                col.dataframe(pd.DataFrame(res[m]), width="stretch", hide_index=True)
            q = st.text_input("Free-text BM25 search", "premium product category 6261", key="bm25_q")
            if q:
                r = live.text_search(q, index=index, k=10)
                st.caption(f"{r['total']:,} matches in {r['took_ms']} ms")
                st.dataframe(pd.DataFrame(r["hits"]), width="stretch", hide_index=True)
        except Exception as e:  # noqa: BLE001
            st.error(f"OpenSearch query failed: {e}")
    else:
        st.info("Connect OpenSearch to see BM25 / vector / RRF candidates.")

    st.subheader(f"Neptune graph candidates for user {user}")
    if nep_s["ok"]:
        try:
            g = live.graph_candidates(int(user), k=10)
            if all(v["rows"].empty for v in g.values()):
                st.info(f"user:{user} is not in the graph (it holds train users only).")
            names = {"peers": "2-hop lookalike users", "cf": "3-hop collaborative ads",
                     "cold": "Cold-start ads via category"}
            for key, title in names.items():
                st.markdown(f"**{title}** · {g[key]['ms']} ms")
                st.dataframe(g[key]["rows"], width="stretch", hide_index=True)
                with st.expander("Gremlin query"):
                    st.code(g[key]["gremlin"] or "(user not in graph)", language="groovy")
        except Exception as e:  # noqa: BLE001
            st.error(f"Neptune query failed: {e}")
    else:
        st.info("Connect Neptune to see graph candidates.")


def audit_tab():
    p = ROOT / "reranking" / "bias_audit.md"
    st.markdown(p.read_text() if p.exists() else "Run `python -m reranking.bias_audit`.")


def tradeoff_tab():
    p = ROOT / "reranking" / "tradeoff.csv"
    if not p.exists():
        st.info("Run `python -m reranking.tradeoff` to fill this tab.")
        return
    t = pd.read_csv(p)
    st.markdown("Accuracy vs. diversity of each policy on the real test subset "
                "(users with more than 10 candidate ads).")
    st.scatter_chart(t, x="ILD", y="NDCG@10", color="policy")
    st.dataframe(t, width="stretch", hide_index=True)


def logs_tab():
    for name in ("exposure", "feedback"):
        p = LOG_DIR / f"{name}.jsonl"
        n = sum(1 for _ in open(p)) if p.exists() else 0
        st.metric(f"{name.title()} events logged", n)
        if n:
            st.dataframe(pd.read_json(p, lines=True).tail(20), width="stretch", hide_index=True)
    st.caption(f"Log folder: {LOG_DIR}")


def main():
    st.set_page_config(page_title="Ad Targeting", layout="wide")
    st.title("Ad Targeting")
    st.caption(f"150 real test users from TaobaoAd_x1 · reranking contract v{CONTRACT_VERSION}")

    catalog = load_catalog()
    rows = load_test_rows()
    c1, c2, c3 = st.columns(3)
    c1.metric("Ads in catalog", f"{len(catalog):,}")
    c2.metric("Cold ads (not in train)", f"{int((~catalog.in_train).sum()):,}")
    c3.metric("Test users", f"{rows.userid.nunique():,}")

    counts = rows.groupby("userid").adgroup_id.nunique().sort_values(ascending=False, kind="stable")
    user, k, policy = sidebar(counts)
    t1, t2, t3, t4, t5 = st.tabs(["Recommendations", "Live retrieval", "Bias audit",
                                  "Trade-offs", "Logs"])
    with t1:
        recommend_tab(catalog, rows, user, k, policy)
    with t2:
        live_tab(rows, user)
    with t3:
        audit_tab()
    with t4:
        tradeoff_tab()
    with t5:
        logs_tab()


main()
