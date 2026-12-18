"""Ad Targeting Capstone Project: Streamlit app (lightweight: streamlit, pandas, pyarrow, numpy).

    streamlit run app/streamlit_app.py

3-stage serving funnel for 150 real TaobaoAd_x1 test users (ui_data/):
  Stage 1  candidate pool per user: OpenSearch BM25 + vector (RRF) + Neptune graph
           (precomputed offline by retrieval/stage1.py; live queries in "Live retrieval")
  Stage 2  LightGBM LambdaRank ranker run live per request (ui_data/ltr_serving.txt),
           blended with the Stage-1 order: alpha * ranker + (1 - alpha) * Stage-1 (min-max)
  Stage 3  IPS, novelty, MMR, advertiser caps + one Thompson-sampling exploration slot
Every slate is timed per stage and logged to logs/telemetry.jsonl (pseudonymised);
feedback goes to logs/feedback.jsonl. Day 10 UI rules: 5-7 cards, one-line reason,
details on demand, evaluator mode, non-personalised mode, clear-history control.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reranking.bandit import ThompsonSlot, explorable  # noqa: E402
from reranking.bias_audit import TAU  # noqa: E402
from reranking.contract import CONTRACT_VERSION  # noqa: E402
from reranking.explain import log_event, reasons  # noqa: E402
from reranking.policies import Policy, rerank_frame, similarity_matrix  # noqa: E402
from reranking.reranker import load_propensities  # noqa: E402

UI_DATA = ROOT / "ui_data"
LOG_DIR = Path(os.environ.get("AD_APP_LOG_DIR", ROOT / "logs"))
SALT = os.environ.get("AD_APP_LOG_SALT", "capstone-team1")      # set a private salt on EC2
PRESETS = {
    "Model order": Policy("model_order"),
    "Diverse (MMR)": Policy("mmr", lam=0.5),
    "Fair to advertisers": Policy("cap", cap=1),
    "Debias exposure (IPS)": Policy("ips", beta=0.5),
    "Balanced": Policy("balanced", beta=0.25, gamma=0.1, lam=0.7, cap=2),
}


# ------------------------------------------------------------------ cached data
CATALOG_COLS = ["adgroup_id", "ad_text", "cate_id", "brand", "customer", "price", "price_tier",
                "train_impressions", "train_clicks", "in_train"]


@st.cache_resource(show_spinner="Loading ad catalog...")
def load_catalog(data_dir: str = str(UI_DATA)) -> pd.DataFrame:
    """The FULL ad catalog (ui_data/ad_catalog.parquet: every train ad + every new ad), with
    train exposure and propensity. Read-only, loaded once per server (cache_resource: no copy
    per request). Falls back to the 150-user sample's candidate ads for older exports."""
    path = Path(data_dir) / "ad_catalog.parquet"
    if path.exists():
        cat = pd.read_parquet(path)
    else:
        cat = pd.read_parquet(Path(data_dir) / "ui_candidates.parquet").drop_duplicates("adgroup_id")
    cat = cat[CATALOG_COLS].copy()
    cat["ad_text"] = cat.ad_text.astype("string[pyarrow]")     # 257k texts: Arrow, not Python str
    cat["in_train"] = cat.in_train.astype(bool)
    cat["price_tier"] = cat.price_tier.astype(str)
    props, default = load_propensities()
    cat["propensity"] = cat.adgroup_id.map(props).fillna(default)
    return cat.sort_values("adgroup_id").reset_index(drop=True)


@st.cache_resource
def catalog_lookup():
    """(sorted adgroup_ids, metadata rows): binary-search lookup of a request's ~160 candidates
    in the 257k-ad catalog takes ~3 ms; a pandas join on that index takes ~22 ms."""
    cat = load_catalog()
    return cat.adgroup_id.to_numpy(), cat.drop(columns="adgroup_id")


def attach_catalog(pool: pd.DataFrame) -> pd.DataFrame:
    """Add catalog metadata to each candidate; candidates missing from the catalog are dropped."""
    ids, meta = catalog_lookup()
    aid = pool.adgroup_id.to_numpy()
    pos = np.minimum(np.searchsorted(ids, aid), len(ids) - 1)
    ok = ids[pos] == aid
    return pd.concat([pool[ok].reset_index(drop=True), meta.take(pos[ok]).reset_index(drop=True)], axis=1)


@st.cache_resource
def popular_ads(n: int = 100) -> pd.DataFrame:
    """Non-personalised list: top-n ads of the whole catalog by smoothed train CTR."""
    cat, g_ctr = load_catalog(), exposure_totals()[0]
    pop = (cat.train_clicks + 20 * g_ctr) / (cat.train_impressions + 20)
    return cat.assign(pop=pop).nlargest(n, "pop").reset_index(drop=True)


POOL_COLS = ["userid", "adgroup_id", "pool_rank", "rrf_score", "model_score", "is_warm", "in_rrf",
             "in_graph_cf", "in_graph_cold", "bm25_rank", "knn_rank", "label"]


@st.cache_resource(show_spinner="Indexing every user's Stage-1 candidates...")
def load_candidates(data_dir: str = str(UI_DATA)):
    """Stage-1 pools (with precomputed Stage-2 scores) for EVERY user of the dataset.

    ui_data/serve_candidates.parquet (8.4M rows) is sorted by userid and stored in row groups
    of ~130 users, so it is NOT loaded into memory: each request reads the one row group that
    holds its user (a few ms). Only the per-group userid ranges, the list of users with a pool
    and the graph paths stay in memory. Older exports fall back to the sample file."""
    import threading
    import pyarrow.parquet as pq

    d = Path(data_dir)
    name = "serve_candidates.parquet" if (d / "serve_candidates.parquet").exists() else "ui_candidates.parquet"
    pf = pq.ParquetFile(d / name)
    col = pf.schema_arrow.get_field_index("userid")
    stats = [pf.metadata.row_group(i).column(col).statistics for i in range(pf.num_row_groups)]
    lo = np.array([s.min for s in stats]); hi = np.array([s.max for s in stats])
    users_with_pool = np.unique(pf.read(columns=["userid"]).column("userid").to_numpy())
    if (d / "serve_kg_paths.parquet").exists():
        kg = pd.read_parquet(d / "serve_kg_paths.parquet")
    else:
        kg = pd.read_parquet(d / "ui_candidates.parquet", columns=["userid", "adgroup_id", "kg_path"])
        kg = kg[kg.kg_path.fillna("") != ""]
    kg = kg.sort_values("userid", kind="stable").reset_index(drop=True)
    kg["kg_path"] = kg.kg_path.astype("string[pyarrow]")
    return {"file": pf, "lock": threading.Lock(), "lo": lo, "hi": hi, "users": users_with_pool,
            "kg": kg, "kg_ranges": _row_ranges(kg.userid.to_numpy())}


def _row_ranges(uid: np.ndarray) -> dict:
    """userid -> (start, end) row range in an array sorted by userid."""
    if not len(uid):
        return {}
    starts = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1]])
    ends = np.r_[starts[1:], len(uid)]
    return {int(uid[s]): (int(s), int(e)) for s, e in zip(starts, ends)}


def user_pool(user) -> pd.DataFrame:
    """One user's Stage-1 pool, read from its row group only, with Stage-1 score and graph paths."""
    c = load_candidates()
    groups = np.flatnonzero((c["lo"] <= user) & (c["hi"] >= user))
    with c["lock"]:
        parts = [c["file"].read_row_group(int(i), columns=POOL_COLS).to_pandas() for i in groups]
    pool = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=POOL_COLS)
    pool = pool[pool.userid == user].sort_values("pool_rank").reset_index(drop=True)
    pool["stage1_score"] = 1.0 / (60 + pool.pool_rank.astype(float))
    ks, ke = c["kg_ranges"].get(int(user), (0, 0))
    paths = dict(zip(c["kg"].adgroup_id.iloc[ks:ke].astype(int), c["kg"].kg_path.iloc[ks:ke]))
    pool["kg_path"] = [paths.get(int(a), "") for a in pool.adgroup_id]
    return pool


@st.cache_resource(show_spinner="Loading users...")
def load_users(data_dir: str = str(UI_DATA)) -> pd.DataFrame:
    """Every user's latest history (ui_data/serve_users.parquet); sample file as fallback."""
    d = Path(data_dir)
    cols = ["userid", "event_idx", "age_level", "final_gender_code", "hist_len", "cate_his",
            "brand_his", "user_in_train"]
    if (d / "serve_users.parquet").exists():
        rows = pd.read_parquet(d / "serve_users.parquet", columns=cols)
    else:
        rows = (pd.read_parquet(d / "ui_test_subset.parquet", columns=cols)
                .sort_values("event_idx").drop_duplicates("userid"))
    users = rows.set_index("userid").sort_index()
    users = users[users.index.isin(load_candidates()["users"])]   # only users with a pool
    users["user_in_train"] = users.user_in_train.astype(bool)
    return users


@st.cache_data(ttl=3600)
def exposure_totals(data_dir: str = str(UI_DATA)):
    exp = pd.read_parquet(Path(data_dir) / "ad_exposure.parquet")
    tot = float(exp.train_impressions.sum())
    return float(exp.train_clicks.sum() / tot), tot, int(len(exp))


# --------------------------------------------------------- cached resources
@st.cache_resource
def serving_config():
    p = UI_DATA / "serving_config.json"
    return json.loads(p.read_text()) if p.exists() else {
        "model_version": "unknown", "warm_model": "warm", "alpha_warm": 0.5, "alpha_cold": 0.5}


@st.cache_resource
def serving_model():
    """Stage-2 LightGBM ranker (ui_data/ltr_serving.txt), loaded once for all sessions.
    Returns None if lightgbm is not installed: the app then uses the exported scores."""
    try:
        from models.lgb_io import load_booster   # normalises CRLF, validates before LightGBM
        return load_booster(UI_DATA / "ltr_serving.txt")
    except Exception as e:  # noqa: BLE001
        print(f"[serving_model] Stage-2 model not loaded, using exported scores: {e}", file=sys.stderr)
        return None


@st.cache_resource
def bandit_prior():
    """Shared, read-only Thompson priors (session feedback is layered on top)."""
    exp = pd.read_parquet(UI_DATA / "ad_exposure.parquet")
    return ThompsonSlot.from_exposure(exp), set(exp.adgroup_id.astype(int))


def user_hash(userid) -> str:
    return hashlib.sha256(f"{SALT}:{userid}".encode()).hexdigest()[:16]


# ------------------------------------------------------------------- pipeline
def _minmax(x: pd.Series) -> pd.Series:
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else pd.Series(0.5, index=x.index)


def recommend(user, k, policy, alpha_w, alpha_c, personalised, explore, seed):
    """One request through the 3-stage funnel. Returns (slate DataFrame, timings, meta)."""
    # one-off loads (cached after the first call) stay outside the timed serving path
    _ = (catalog_lookup(), popular_ads(), load_candidates(), load_users(), serving_model(),
         bandit_prior(), load_propensities())  # warm caches outside the timer; `_ =` stops st magic
    t = {}
    t0 = time.perf_counter()
    if personalised:
        pool = attach_catalog(user_pool(user))
        urow = load_users().loc[user]
        pool["cate_his"] = [urow.cate_his] * len(pool)
        pool["brand_his"] = [urow.brand_his] * len(pool)
        pool["hist_len"] = urow.hist_len
        pool["user_in_train"] = bool(urow.user_in_train)
    else:                               # non-personalised mode: popular ads, no profile used
        pool = popular_ads().assign(userid=user, stage1_score=lambda d: d["pop"],
                                    model_score=lambda d: d["pop"], is_warm=True,
                                    label=0, kg_path="", in_graph_cf=False, in_graph_cold=False)
    t["stage1_ms"] = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    booster = serving_model()
    if personalised and booster is not None:      # live Stage-2 inference (LightGBM LambdaRank)
        from models.ltr import build_features
        X, _ = build_features(pool, [], serving_config().get("global_ctr", 0.05))
        pool["model_score"] = booster.predict(X)
    s1, model = _minmax(pool.stage1_score), _minmax(pool.model_score)
    pool["alpha_eff"] = np.where(pool.is_warm, alpha_w, alpha_c)
    pool["score"] = pool.alpha_eff * model + (1 - pool.alpha_eff) * s1
    t["stage2_ms"] = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    _, total, n_ads = exposure_totals()
    top = rerank_frame(pool, policy, k, total, n_ads)
    explored = None
    if explore and personalised:
        prior, train_ads = bandit_prior()
        b = ThompsonSlot(global_ctr=prior.global_ctr, slot=min(4, k),
                         clicks={**prior.clicks, **st.session_state.get("bandit_clicks", {})},
                         skips={**prior.skips, **st.session_state.get("bandit_skips", {})})
        props, _ = load_propensities()
        order, explored = b.apply(top.adgroup_id.tolist(), pool.sort_values("score", ascending=False)
                                  .adgroup_id.tolist(), explorable(props, train_ads), seed=seed)
        if explored is not None:
            row = pool[pool.adgroup_id == explored].assign(rel=np.nan, novelty=np.nan, final=np.nan)
            top = (pd.concat([top, row]).drop_duplicates("adgroup_id")
                   .set_index("adgroup_id").loc[order].reset_index())
    t["stage3_ms"] = (time.perf_counter() - t2) * 1000
    t["total_ms"] = sum(t.values())
    base_rank = {a: i + 1 for i, a in enumerate(pool.sort_values("score", ascending=False).adgroup_id)}
    return top, t, {"explored": explored, "base_rank": base_rank, "pool_size": len(pool)}


def slate_health(top):
    n = len(top)
    sim = similarity_matrix(top) if n > 1 else np.ones((1, 1))
    ild = 1 - (sim.sum() - n) / (n * (n - 1)) if n > 1 else 0.0
    return ild, top.cate_id.nunique(), int((~top.in_train.astype(bool)).sum())


# ---------------------------------------------------------------------- UI
def sidebar(users):
    cfg = serving_config()
    with st.sidebar:
        persona = st.radio("Persona", ["Existing user", "New user (cold start)"], key="persona",
                           help="New users have browsing history but no ad impressions in training.")
        ids = (users.index[users.user_in_train] if persona == "Existing user"
               else users.index[~users.user_in_train]).to_numpy()
        key = f"user_{persona}"
        st.session_state.setdefault(key, str(int(ids[0])))

        def _random_user(key=key, ids=ids):
            st.session_state[key] = str(int(np.random.default_rng().choice(ids)))

        typed = st.text_input(f"User ID ({len(ids):,} {persona.split(' ')[0].lower()} users)",
                              key=key, help="Any user id from the dataset, or pick one at random.")
        st.button("Random user", key=f"rand_{persona}", on_click=_random_user)
        try:
            user = int(typed.strip())
        except ValueError:
            user = -1
        if user not in set(ids.tolist()):
            st.warning(f"No {persona.lower()} with id '{typed}'. Showing user {int(ids[0])}.")
            user = int(ids[0])
        k = st.slider("Ads to show", 5, 10, 7, key="k")
        personalised = st.toggle("Personalised ranking", value=True, key="personalised",
                                 help="Off = popular ads only, no profile used (DSA Art. 38 / GDPR Art. 21).")
        explore = st.toggle("Exploration slot (Thompson sampling, slot 4)", value=True, key="explore")
        preset = st.radio("Reranking", list(PRESETS), key="preset")
        p = PRESETS[preset]
        with st.expander("Fine-tune"):
            a_w = st.slider("Stage-2 weight, existing users (1 = ranker only, 0 = Stage-1 order)",
                            0.0, 1.0, float(cfg["alpha_warm"]), 0.05, key="a_w")
            a_c = st.slider("Stage-2 weight, new users / new ads", 0.0, 1.0,
                            float(cfg["alpha_cold"]), 0.05, key="a_c")
            beta = st.slider("IPS strength", 0.0, 1.0, p.beta, 0.05, key=f"b_{preset}")
            gamma = st.slider("Novelty weight", 0.0, 1.0, p.gamma, 0.05, key=f"g_{preset}")
            lam = st.slider("MMR relevance weight (1 = off)", 0.0, 1.0, p.lam, 0.05, key=f"l_{preset}")
            cap = st.slider("Max ads per advertiser (0 = off)", 0, 5, p.cap, key=f"c_{preset}")
        evaluator = st.toggle("Evaluator mode (scores and timings)", value=False, key="evaluator")
        if st.button("Clear my session history", key="clear"):
            for key in ("feedback_given", "bandit_clicks", "bandit_skips", "last_impression"):
                st.session_state.pop(key, None)
            st.success("Session history cleared.")
    return user, k, Policy(preset, beta, gamma, lam, cap), a_w, a_c, personalised, explore, evaluator


def recommend_tab(users, user, k, policy, a_w, a_c, personalised, explore, evaluator):
    cfg = serving_config()
    urow = users.loc[user]
    is_new = not bool(urow.user_in_train)
    seed = int(st.session_state.setdefault("seed", np.random.default_rng().integers(1 << 30)))
    top, t, meta = recommend(user, k, policy, a_w, a_c, personalised, explore, seed)

    key = (int(user), policy, k, a_w, a_c, personalised, explore)
    if st.session_state.get("last_key") != key:
        imp = uuid.uuid4().hex
        log_event(LOG_DIR, "telemetry", {
            "impression_id": imp, "user_hash": user_hash(user), "persona": "new" if is_new else "existing",
            "personalised": personalised, "model_version": cfg["model_version"],
            "policy": policy.__dict__, "k": k, "shown": [int(a) for a in top.adgroup_id],
            "ranks": list(range(1, len(top) + 1)), "is_warm": [bool(x) for x in top.is_warm],
            "alpha_eff": [float(x) for x in top.alpha_eff], "explored": meta["explored"],
            "latency_ms": {k_: round(v, 2) for k_, v in t.items()}, "degraded": False})
        st.session_state.update(last_key=key, last_impression=imp)

    if is_new:
        st.info("New user: no ad history yet, so these ads are matched to your browsing interests "
                "and to what similar users clicked.")
    st.caption("AI-ranked: ordered by a model that uses your browsing categories and brands. "
               "Turn off 'Personalised ranking' in the sidebar for a non-personalised list.")
    ild, n_cat, n_new = slate_health(top)
    m = st.columns(4)
    m[0].metric("Variety (ILD)", f"{ild:.2f}")
    m[1].metric("Categories", n_cat)
    m[2].metric("New ads shown", n_new)
    m[3].metric("Response time", f"{t['total_ms']:.0f} ms")

    g_ctr = exposure_totals()[0]
    hist_c, hist_b = list(urow.cate_his), list(urow.brand_his)
    for i, r in enumerate(top.itertuples()):
        with st.container(border=True):
            left, right = st.columns([5, 2])
            badges = []
            if not bool(r.in_train):
                badges.append(":green[New ad]")
            if r.adgroup_id == meta["explored"]:
                badges.append(":orange[Exploring]")
            if getattr(r, "in_graph_cf", False):
                badges.append(":blue[Similar users]")
            left.markdown(f"**{i + 1}. Ad {r.adgroup_id}** {' '.join(badges)}  \n{r.ad_text}")
            why = reasons(r._asdict(), meta["base_rank"].get(r.adgroup_id, i + 1), i + 1,
                          hist_c, hist_b, g_ctr)
            if r.adgroup_id == meta["explored"]:
                why.insert(0, "Shown to learn whether new or rarely shown ads like this work for you")
            left.caption(why[0] if why else "Popular with similar users")
            with left.expander("Why this ad?"):
                for w in why:
                    st.write("• " + w)
                if getattr(r, "kg_path", ""):
                    st.write("• Graph path: " + r.kg_path.replace("T1_U_", "you → ").replace(
                        "T1_E_IMP_", "impression ").replace("T1_A_", "ad ").replace("T1_C_", "category "))
            fb = None
            if right.button("Relevant", key=f"up_{user}_{r.adgroup_id}"):
                fb = 1
            if right.button("Not relevant", key=f"down_{user}_{r.adgroup_id}"):
                fb = -1
            if fb is not None:
                bucket = "bandit_clicks" if fb > 0 else "bandit_skips"
                d = st.session_state.setdefault(bucket, {})
                d[int(r.adgroup_id)] = d.get(int(r.adgroup_id), 0) + 1
                log_event(LOG_DIR, "feedback", {"impression_id": st.session_state.get("last_impression"),
                                                "user_hash": user_hash(user), "adgroup_id": int(r.adgroup_id),
                                                "rank": i + 1, "feedback": fb, "policy": policy.name})
                right.success("Thanks, saved")

    if evaluator:
        st.markdown("**Evaluator mode**")
        st.write({k_: f"{v:.2f} ms" for k_, v in t.items()} | {
            "model_version": cfg["model_version"], "pool_size": meta["pool_size"]})
        cols = [c for c in ["adgroup_id", "score", "alpha_eff", "is_warm", "stage1_score", "model_score",
                            "propensity", "novelty", "label"] if c in top.columns]
        st.dataframe(top[cols].rename(columns={"label": "clicked_in_test_log"}),
                     width="stretch", hide_index=True)


@st.cache_data(ttl=60, show_spinner="Checking OpenSearch and Neptune...")
def service_status(index, settings_fingerprint):
    from retrieval import live
    return live.opensearch_status(index), live.neptune_status()


def _status_line(st_obj, s):
    extra = {"OpenSearch": f"{s.get('docs', 0):,} docs in '{s.get('index')}'",
             "Neptune": f"{s.get('vertices', 0):,} vertices, {s.get('cold_ads', 0):,} cold-start ads"}
    if s["ok"]:
        st_obj.success(f"{s['service']} ({s['mode']} mode): connected · {extra[s['service']]}")
    elif s["service"] == "Neptune":     # expected off-AWS: Neptune only answers inside its VPC
        st_obj.info("Neptune: not connected from this machine. Neptune only answers inside AWS "
                    "(Neptune Workbench or EC2 in the same VPC). The Recommendations tab already "
                    "uses the graph candidates computed in advance for every user.")
    else:
        st_obj.warning(f"{s['service']} ({s['mode']} mode): {s['detail']}")


def connection_form(settings, open_):
    """Type the OpenSearch details here instead of editing .env by hand: applied at once and
    saved to a correct .env (UTF-8, git-ignored) so the next start remembers them."""
    with st.expander("Connection settings (OpenSearch)", expanded=open_):
        loaded = settings.LOADED_ENV_FILES
        st.caption(f"Settings file in use: {loaded[0] if loaded else 'none found'} · "
                   f"OpenSearch mode now: {settings.opensearch_mode()}")
        with st.form("os_connect"):
            host = st.text_input("OpenSearch endpoint (no https://)",
                                 "" if settings.is_placeholder(settings.env("OPENSEARCH_HOST"))
                                 else settings.env("OPENSEARCH_HOST"))
            user_ = st.text_input("User", "" if settings.is_placeholder(settings.env("OPENSEARCH_USER"))
                                  else settings.env("OPENSEARCH_USER"))
            pwd = st.text_input("Password", type="password",
                                help="Kept only in your local .env (git-ignored), never on GitHub.")
            idx = st.text_input("Index", settings.opensearch_index())
            save = st.checkbox("Remember (save to .env)", value=True)
            if st.form_submit_button("Connect"):
                host = host.strip().replace("https://", "").rstrip("/")
                if not (host and user_.strip() and pwd):
                    st.warning("Fill in endpoint, user and password.")
                    return
                vals = {"OPENSEARCH_MODE": "aws", "OPENSEARCH_HOST": host,
                        "OPENSEARCH_USER": user_.strip(), "OPENSEARCH_PASSWORD": pwd,
                        "OPENSEARCH_INDEX": idx.strip() or "team1_ads", "OPENSEARCH_URL": ""}
                if save:
                    settings.save_env(vals)
                else:
                    os.environ.update(vals)
                st.session_state["_pending_index"] = vals["OPENSEARCH_INDEX"]
                service_status.clear()
                st.rerun()


def live_tab(users, user):
    try:
        from retrieval import live, settings
    except ImportError as e:
        st.info(f"Live retrieval needs opensearch-py and gremlinpython ({e}).")
        return
    st.markdown("Stage 1 candidate generation. Connection settings come from `.env` "
                "(`OPENSEARCH_MODE` / `NEPTUNE_MODE` = `local` or `aws`; see `.env.example`).")
    if "_pending_index" in st.session_state:          # set by the connection form, before the widget
        st.session_state["os_index"] = st.session_state.pop("_pending_index")
    index = st.text_input("OpenSearch index", settings.opensearch_index(), key="os_index")
    if st.button("Recheck connections (re-reads .env)", key="recheck"):
        settings.reload_env()
        service_status.clear()
    os_s, nep_s = service_status(index, settings.fingerprint())
    _status_line(st, os_s)
    _status_line(st, nep_s)
    connection_form(settings, open_=not os_s["ok"])

    last = users.loc[user]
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
                st.info(f"User {user} is not in the graph (it holds training users only).")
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
        st.info("Live graph queries need Neptune (inside AWS). Graph candidates for this user are "
                "already part of their Recommendations (marked in evaluator mode).")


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


def results_tab():
    """Offline evaluation tables for the defense (from reports/)."""
    for title, p in (("Stage 1 retrieval (test)", ROOT / "reports" / "stage1_test.json"),
                     ("Stage 2 ranking (test)", ROOT / "reports" / "stage2_results.md")):
        st.subheader(title)
        if not p.exists():
            st.info(f"Run the pipeline to create {p.name}.")
        elif p.suffix == ".md":
            st.markdown(p.read_text())
        else:
            r = json.loads(p.read_text())
            st.dataframe(pd.DataFrame({"Recall@100": r["recall@100"]}), width="stretch")
            st.dataframe(pd.DataFrame(r["latency_ms"]).T, width="stretch")


def logs_tab():
    for name in ("telemetry", "feedback"):
        p = LOG_DIR / f"{name}.jsonl"
        n = sum(1 for _ in open(p)) if p.exists() else 0
        st.metric(f"{name.title()} events logged", n)
        if n:
            st.dataframe(pd.read_json(p, lines=True).tail(20), width="stretch", hide_index=True)
    st.caption(f"Log folder: {LOG_DIR}")


def main():
    st.set_page_config(page_title="Ad Targeting Capstone Project", layout="wide")
    st.title("Ad Targeting Capstone Project")
    users = load_users()
    catalog = load_catalog()
    st.caption(f"Capstone data (TaobaoAd_x1, 1.24M impressions) · every user and every ad · "
               f"model {serving_config()['model_version']} · reranking contract v{CONTRACT_VERSION}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ads in catalog", f"{len(catalog):,}")
    c2.metric("New ads (not in train)", f"{int((~catalog.in_train.astype(bool)).sum()):,}")
    c3.metric("Users", f"{len(users):,}")
    c4.metric("New users (not in train)", f"{int((~users.user_in_train).sum()):,}")

    user, k, policy, a_w, a_c, personalised, explore, evaluator = sidebar(users)
    tabs = st.tabs(["Recommendations", "Live retrieval", "Results", "Bias audit", "Trade-offs", "Logs"])
    with tabs[0]:
        recommend_tab(users, user, k, policy, a_w, a_c, personalised, explore, evaluator)
    with tabs[1]:
        live_tab(users, user)
    with tabs[2]:
        results_tab()
    with tabs[3]:
        audit_tab()
    with tabs[4]:
        tradeoff_tab()
    with tabs[5]:
        logs_tab()


main()
