"""AI Business Analytics Assistant — Streamlit app.

Run:  streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import llm  # noqa: E402
from app.answer import generate_answer, suggested_questions  # noqa: E402
from app.config import DatasetConfig, Dimension, Metric, auto_config, get_config, list_configs  # noqa: E402
from app.dashboard import breakdown, kpis, monthly_trend, profile  # noqa: E402
from app.executor import find_anomalies  # noqa: E402
from app.fmt import fmt_num  # noqa: E402
from app.loaders import WORKING, clean_uploaded, load_log  # noqa: E402
from app.report import build_pdf  # noqa: E402
from app.sql_runner import Dataset  # noqa: E402

st.set_page_config(page_title="AI Business Analytics Assistant", page_icon="📊", layout="wide")

ACCENT = "#1d4ed8"
st.markdown(f"""
<style>
  .block-container {{padding-top: 3rem; max-width: 1200px;}}
  .card {{border: 1px solid #e5e7eb; border-radius: 12px; padding: 1rem 1.2rem; background: #ffffff; margin-bottom: .6rem;}}
  .lbl {{font-size: .72rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: #6b7280; margin: .7rem 0 .15rem;}}
  .answer {{font-size: 1.12rem; line-height: 1.55;}}
  .badge-ok {{display:inline-block; background:#ecfdf5; color:#047857; border:1px solid #a7f3d0; border-radius:999px; padding:.1rem .6rem; font-size:.78rem;}}
  .badge-warn {{display:inline-block; background:#fff7ed; color:#c2410c; border:1px solid #fed7aa; border-radius:999px; padding:.1rem .6rem; font-size:.78rem;}}
  .muted {{color:#6b7280; font-size:.85rem;}}
  .alert {{border-left: 4px solid #f59e0b; background:#fffbeb; padding:.6rem .9rem; border-radius:6px; margin-bottom:.5rem;}}
  div[data-testid="stMetricValue"] {{font-size: 1.6rem;}}
</style>
""", unsafe_allow_html=True)

BUILT_IN_TITLES = {"superstore": "Sample Superstore (US retail, clean)",
                   "online_retail": "Online Retail II (UK gift shop, messy)",
                   "olist": "Olist (Brazil marketplace, 7 linked tables)",
                   "rossmann": "Rossmann (German drugstores, promotions)"}


# --------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading dataset…")
def open_builtin(name: str) -> Dataset:
    return Dataset.open(get_config(name))


def built_in_available() -> list[str]:
    out = []
    names = [n for n in BUILT_IN_TITLES if n in list_configs()] + [n for n in list_configs() if n not in BUILT_IN_TITLES]
    for n in names:
        cfg = get_config(n)
        if all((WORKING / f).exists() for f in cfg.tables.values()):
            out.append(n)
    return out


def fmtv(v, kind, cfg):
    return fmt_num(v, kind, cfg.currency, cfg.number_style)


# --------------------------------------------------------------------------- charts
def render_chart(chart: dict | None, cfg: DatasetConfig, key: str):
    if not chart:
        return
    df = chart["df"].copy()
    t = chart["type"]
    title = chart.get("title", "")
    if t == "grouped":
        fig = go.Figure()
        for y, name, col in zip(chart["ys"], chart["names"], ["#94a3b8", ACCENT]):
            fig.add_bar(x=df[chart["x"]].astype(str), y=df[y], name=name, marker_color=col)
        fig.update_layout(barmode="group")
    elif t == "forecast":
        fig = px.line(df, x=chart["x"], y=chart["y"], color=chart.get("color"),
                      color_discrete_map={"Actual": ACCENT, "Forecast": "#f59e0b"}, markers=True)
    elif t == "line":
        fig = px.line(df, x=chart["x"], y=chart["y"], markers=len(df) <= 40)
        fig.update_traces(line_color=ACCENT)
    else:
        x = df[chart["x"]].astype(str).str.slice(0, 40)
        hl = set(map(str, chart.get("highlight", [])))
        colors = [ACCENT if (not hl or str(v) in hl) else "#cbd5e1" for v in df[chart["x"]].astype(str)]
        fig = go.Figure(go.Bar(x=x, y=df[chart["y"]], marker_color=colors))
        fig.update_xaxes(type="category")
        if not chart.get("keep_order"):
            fig.update_xaxes(categoryorder="array", categoryarray=list(x))
    fig.update_layout(title=dict(text=title, font=dict(size=14)), height=340, margin=dict(l=10, r=10, t=45, b=10),
                      plot_bgcolor="white", yaxis_title=None, xaxis_title=None, legend_title=None,
                      yaxis=dict(gridcolor="#f1f5f9", tickprefix=cfg.currency if cfg.currency and _is_money(chart, cfg) else ""))
    st.plotly_chart(fig, width='stretch', key=key)


def _is_money(chart, cfg) -> bool:
    t = chart.get("title", "").lower()
    return any(m.format == "currency" and m.label.lower() in t for m in cfg.metrics.values())


# --------------------------------------------------------------------------- answer card
def render_answer(i: int, q: str, r, cfg: DatasetConfig, ds: Dataset):
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        if r.status in ("clarify", "unavailable"):
            st.markdown(f"<div class='answer'>{_md(r.headline)}</div>", unsafe_allow_html=True)
            if r.options:
                cols = st.columns(len(r.options))
                for j, opt in enumerate(r.options):
                    if cols[j].button(opt, key=f"opt{i}{j}"):
                        st.session_state.pending = opt
                        st.rerun()
            if r.fallback is not None:
                st.markdown(f"<div class='lbl'>Meanwhile, my best guess — {r.options[0].lower()}</div>", unsafe_allow_html=True)
                _card_body(i * 100 + 99, r.fallback, cfg, ds, q)
            return
        if r.status == "error":
            st.error(r.headline)
            _show_how(r, ds, i)
            return
        _card_body(i, r, cfg, ds, q)


def _md(s: str) -> str:
    import re
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s or "").replace("$", "&#36;")


def _card_body(i: int, r, cfg: DatasetConfig, ds: Dataset, q: str):
    st.markdown("<div class='lbl'>Answer</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='answer'>{_md(r.headline)}</div>", unsafe_allow_html=True)
    for d in r.details:
        st.markdown(f"<div class='muted'>{_md(d)}</div>", unsafe_allow_html=True)
    if r.root_cause:
        st.markdown("<div class='lbl'>Root cause</div>", unsafe_allow_html=True)
        st.markdown(_md(r.root_cause), unsafe_allow_html=True)
    render_chart(r.chart, cfg, key=f"chart{i}")
    if r.context:
        st.markdown("<div class='lbl'>Context</div>", unsafe_allow_html=True)
        st.markdown(_md(r.context), unsafe_allow_html=True)
    if r.recommendation:
        st.markdown("<div class='lbl'>Recommendation</div>", unsafe_allow_html=True)
        st.markdown(f"💡 {_md(r.recommendation)}", unsafe_allow_html=True)
    if r.explanation:
        st.markdown(f"<div class='lbl'>In plain words ({r.narrative_source})</div>", unsafe_allow_html=True)
        st.markdown(_md(r.explanation), unsafe_allow_html=True)
    ok = not r.untraced and all(c[1] for c in r.checks)
    badge = (f"<span class='badge-ok'>✓ Verified — {r.numbers_traced}/{r.numbers_checked} numbers traced to computed results</span>"
             if ok else f"<span class='badge-warn'>⚠ {sum(not c[1] for c in r.checks)} check(s) need attention — see below</span>")
    c1, c2 = st.columns([4, 1])
    c1.markdown(badge, unsafe_allow_html=True)
    saved = st.session_state.setdefault("saved", [])
    if c2.button("Save to report", key=f"save{i}"):
        saved.append((q, r))
        st.toast("Added to the PDF report")
    _show_how(r, ds, i)


def _show_how(r, ds: Dataset, i: int):
    with st.expander("🔍 Show how I calculated this"):
        p = r.plan
        st.markdown(f"**Plan** — intent `{p.intent}` ({p.question_type}), metric `{p.metric}`, "
                    f"dimension `{p.dimension}`, filters `{p.filters or '—'}`, period "
                    f"`{p.period.label if p.period else 'all data'}`"
                    + (f" vs `{p.period_b.label}`" if p.period_b else "") + f" · planner: `{p.planner}`")
        if p.assumptions:
            st.markdown("**Assumptions**\n" + "\n".join(f"- {a}" for a in p.assumptions))
        if r.plan.metric and r.plan.metric in ds.config.metrics:
            m = ds.config.metrics[r.plan.metric]
            st.markdown(f"**Definition** — {m.label} = `{m.sql}` (from the dataset config)")
        for k, (purpose, sql) in enumerate(r.queries):
            st.markdown(f"<span class='muted'>{k + 1}. {purpose}</span>", unsafe_allow_html=True)
            st.code(sql, language="sql")
        for name, df in r.tables:
            st.markdown(f"**{name}**")
            st.dataframe(df, width='stretch', hide_index=True)
        st.markdown("**Checks**")
        for name, passed, detail in r.checks:
            st.markdown(f"{'✅' if passed else '⚠️'} {name}" + (f" — <span class='muted'>{detail}</span>" if detail else ""),
                        unsafe_allow_html=True)
        log = load_log(ds.config.name)
        if log:
            st.markdown("**Data cleaning applied before analysis**")
            st.dataframe(pd.DataFrame(log), width='stretch', hide_index=True)


# --------------------------------------------------------------------------- sidebar
def sidebar() -> tuple[Dataset | None, str]:
    st.sidebar.markdown("## 📊 Analytics Assistant")
    st.sidebar.caption("Upload your data, ask in plain English (or Hindi/Hinglish), get the analysis an analyst would give you.")
    avail = built_in_available()
    options = avail + ["__upload__"]
    labels = {**BUILT_IN_TITLES, "__upload__": "⬆️ Upload my own file (CSV / Excel)"}
    choice = st.sidebar.selectbox("Dataset", options, format_func=lambda x: labels.get(x, x))
    if st.session_state.get("dataset") != choice:
        st.session_state.dataset = choice
        st.session_state.history = []
        st.session_state.plans = []
        st.session_state.saved = []
        st.session_state.pop("pending", None)
    ds = None
    if choice == "__upload__":
        ds = upload_flow()
    else:
        ds = open_builtin(choice)
        st.session_state["_current_dataset_id"] = f"builtin:{choice}"

    if ds is not None:
        dataset_id = st.session_state.pop("_current_dataset_id", f"builtin:{choice}")
        st.session_state["_active_dataset_id"] = dataset_id
        if st.session_state.get("_chat_dataset_id") != dataset_id:
            st.session_state["_chat_dataset_id"] = dataset_id
            st.session_state.history = []
            st.session_state.plans = []
            st.session_state.saved = []
            st.session_state.pop("pending", None)

    st.sidebar.divider()
    st.sidebar.markdown("**Language model**")
    provs = ["none", "gemini"]
    names = {"none": "Rule based", "gemini": "Gemini"}
    cur = os.getenv("LLM_PROVIDER", "none")
    prov = st.sidebar.selectbox("Planner", provs, index=provs.index(cur) if cur in provs else 0, format_func=names.get)
    model = llm.DEFAULT_MODELS.get(prov)
    if model:
        os.environ["LLM_MODEL"] = model
        st.sidebar.caption(f"Model: {model}")
    else:
        st.sidebar.caption("Model: Not applicable (runs offline)")
    keyvar = "GEMINI_API_KEY" if prov == "gemini" else None
    if keyvar and not os.getenv(keyvar):
        k = st.sidebar.text_input(f"{keyvar}", type="password", help="Kept only for this session")
        if k:
            os.environ[keyvar] = k
    if prov != "none" and not llm.is_available(prov):
        st.sidebar.warning("No API key yet — using the offline planner.")
    st.sidebar.caption("The LLM only plans the analysis and words the explanation. Every number comes from SQL on your data, and is checked before you see it.")
    return ds, prov


def upload_flow() -> Dataset | None:
    f = st.sidebar.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
    cur = st.sidebar.selectbox("Currency", ["₹", "$", "£", "€", ""], index=0)
    if not f:
        st.info("Upload a CSV or Excel file in the sidebar. Messy files are fine: ₹ and lakh numbers, DD-MM-YYYY dates, blank rows.")
        return None
    fingerprint = hashlib.sha256(f.getvalue()).hexdigest()[:12]
    key = f"upl_{fingerprint}_{cur}"
    st.session_state["_current_dataset_id"] = key
    if key not in st.session_state:
        if f.name.endswith(".csv"):
            raw = None
            for enc in ("utf-8", "cp1252", "latin1"):
                try:
                    f.seek(0)
                    raw = pd.read_csv(f, encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
        else:
            raw = pd.read_excel(f)
        name = Path(f.name).stem.lower().replace(" ", "_")[:30] or "uploaded"
        df, log = clean_uploaded(raw, name)
        cfg = auto_config(df, name, title=f.name, currency=cur)
        st.session_state[key] = (df, log.steps, cfg)
    df, steps, cfg = st.session_state[key]
    with st.sidebar.expander("Column mapping (check and confirm)", expanded=False):
        roles = []
        for c in df.columns:
            role = "metric (sum)" if c in cfg.metrics else "dimension" if c in cfg.dimensions else \
                "date" if c == cfg.time_column else "ignore"
            roles.append({"column": c, "role": role})
        edited = st.data_editor(pd.DataFrame(roles), hide_index=True, key=key + "_map",
                                column_config={"role": st.column_config.SelectboxColumn(
                                    options=["metric (sum)", "dimension", "date", "ignore"])})
        if st.button("Apply mapping", key=key + "_apply"):
            metrics = {k: v for k, v in cfg.metrics.items() if k == "count"}
            dims, tcol = {}, ""
            for _, row in edited.iterrows():
                c = row["column"]
                if row["role"] == "metric (sum)" and pd.api.types.is_numeric_dtype(df[c]):
                    metrics[c] = cfg.metrics.get(c) or Metric(sql=f"SUM({c})", label=c.replace("_", " ").title(), synonyms=[c.replace("_", " ")])
                elif row["role"] == "dimension":
                    dims[c] = Dimension(column=c, label=c.replace("_", " ").title(), synonyms=[c.replace("_", " "), c])
                elif row["role"] == "date":
                    tcol = c
            cfg = cfg.model_copy(update={"metrics": metrics, "dimensions": dims, "time_column": tcol,
                                         "default_metric": next((k for k in metrics if k != "count"), "count")})
            cfg.dashboard = {"kpis": list(metrics)[:4], "breakdowns": list(dims)[:2], "top": list(dims)[0] if dims else None}
            st.session_state[key] = (df, steps, cfg)
            st.session_state.pop(key + "_ds", None)
    if key + "_ds" not in st.session_state:
        st.session_state[key + "_ds"] = Dataset.open(cfg, frames={"uploaded": df})
        st.session_state["upload_log"] = steps
    return st.session_state[key + "_ds"]


# --------------------------------------------------------------------------- pages
def page_dashboard(ds: Dataset):
    cfg = ds.config
    st.markdown(f"### {cfg.title}")
    st.caption(cfg.description)
    ks = kpis(ds)
    cols = st.columns(len(ks))
    for c, k in zip(cols, ks):
        delta = None
        if k["prev"] and k["format"] == "percent":
            delta = f"{(k['value'] - k['prev']) * 100:+.1f} pts vs {k['prev_period']}"
        elif k["prev"]:
            delta = f"{(k['value'] - k['prev']) / abs(k['prev']) * 100:+.1f}% vs {k['prev_period']}"
        c.metric(f"{k['label']} · {k['period']}", fmtv(k["value"], k["format"], cfg), delta,
                 delta_color="normal" if k["higher_is_better"] else "inverse")
    alerts = find_anomalies(ds)
    st.session_state["alerts"] = alerts
    if alerts:
        st.markdown("#### 🔔 Alerts")
        for a in alerts[:4]:
            st.markdown(f"<div class='alert'><b>Unusual {a['direction']} in {a['label'].lower()}</b> — week of "
                        f"{a['week']:%d %b %Y}: {fmtv(a['value'], a['format'], cfg)} vs about "
                        f"{fmtv(a['expected'], a['format'], cfg)} in a normal week.</div>", unsafe_allow_html=True)
    tr = monthly_trend(ds)
    left, right = st.columns([3, 2])
    if tr is not None and len(tr) > 1:
        with left:
            render_chart({"type": "line", "df": tr, "x": "month", "y": "value",
                          "title": f"{cfg.metrics[cfg.default_metric].label} by month"}, cfg, "dash_trend")
    bds = [b for b in cfg.dashboard.get("breakdowns", []) if b in cfg.dimensions]
    if bds:
        with right:
            b = bds[0]
            df = breakdown(ds, b)
            render_chart({"type": "bar", "df": df, "x": "member", "y": "value",
                          "title": f"{cfg.metrics[cfg.default_metric].label} by {cfg.dimensions[b].label.lower()}"}, cfg, "dash_b0")
    cols = st.columns(2)
    rest = ([cfg.dashboard["top"]] if cfg.dashboard.get("top") in cfg.dimensions else []) + bds[1:3]
    for j, b in enumerate(rest[:2]):
        with cols[j]:
            df = breakdown(ds, b, limit=10)
            render_chart({"type": "bar", "df": df, "x": "member", "y": "value",
                          "title": f"Top {cfg.dimensions[b].label.lower()} by {cfg.metrics[cfg.default_metric].label.lower()}"},
                         cfg, f"dash_b{j + 1}")
    st.markdown("#### Suggested questions")
    qs = suggested_questions(ds)
    cols = st.columns(2)
    for j, s in enumerate(qs):
        if cols[j % 2].button(s, key=f"dsq{j}", width='stretch'):
            st.session_state.pending = s
            st.session_state.goto_chat = True
            st.rerun()


def page_chat(ds: Dataset, provider: str):
    cfg = ds.config
    if st.button("＋ New chat", key="new_chat"):
        st.session_state.history = []
        st.session_state.plans = []
        st.session_state.pop("pending", None)
        st.rerun()
    hist = st.session_state.setdefault("history", [])
    if not hist:
        st.markdown(f"#### Ask anything about **{cfg.title}**")
        st.caption("Try English, Hindi or Hinglish — e.g. *“2017 mein sabse zyada munafa kis region ka hua?”*. "
                   "Follow-ups work too: *“now only for 2016”*.")
        cols = st.columns(2)
        for j, s in enumerate(suggested_questions(ds)):
            if cols[j % 2].button(s, key=f"sq{j}", width='stretch'):
                st.session_state.pending = s
                st.rerun()
    for i, (q, r) in enumerate(hist):
        render_answer(i, q, r, cfg, ds)
    q = st.chat_input("Ask a question about your data…")
    q = q or st.session_state.pop("pending", None)
    if q:
        with st.spinner("Planning, querying and checking…"):
            r = generate_answer(ds, q, st.session_state.setdefault("plans", []), provider=provider)
        hist.append((q, r))
        if r.status == "ok":
            st.session_state.plans.append(r.plan)
        st.rerun()


def page_data(ds: Dataset):
    cfg = ds.config
    st.markdown("#### Data understanding")
    st.caption("Profile of the analysis view the assistant queries (after cleaning and joins).")
    st.dataframe(profile(ds), width='stretch', hide_index=True)
    log = load_log(cfg.name) or st.session_state.get("upload_log", [])
    if log:
        st.markdown("#### Cleaning log")
        st.dataframe(pd.DataFrame(log), width='stretch', hide_index=True)
    st.markdown("#### Dataset config")
    st.caption("One fixed definition per metric — so “sales” always means the same calculation.")
    st.dataframe(pd.DataFrame([{"metric": k, "label": m.label, "definition": m.sql, "format": m.format}
                               for k, m in cfg.metrics.items()]), width='stretch', hide_index=True)
    st.dataframe(pd.DataFrame([{"dimension": k, "column": d.column, "label": d.label} for k, d in cfg.dimensions.items()]),
                 width='stretch', hide_index=True)
    with st.expander("Sample rows"):
        st.dataframe(ds.run("SELECT * FROM data LIMIT 200", "Sample rows"), width='stretch')


def page_report(ds: Dataset):
    cfg = ds.config
    saved = st.session_state.get("saved", [])
    st.markdown("#### PDF report")
    st.caption("Includes the dashboard numbers, alerts and every answer you saved with “Save to report”.")
    st.write(f"{len(saved)} saved answer(s).")
    for q, _ in saved:
        st.markdown(f"- {q}")
    if st.button("Build PDF"):
        pdf = build_pdf(cfg.title, cfg, kpis(ds), st.session_state.get("alerts") or find_anomalies(ds), saved)
        st.download_button("⬇️ Download report", pdf, file_name=f"{cfg.name}_insights.pdf", mime="application/pdf")


def main():
    ds, provider = sidebar()
    if ds is None:
        return
    tabs = ["💬 Ask", "📈 Dashboard", "🧾 Data & cleaning", "📄 Report"]
    if st.session_state.pop("goto_chat", False):
        st.session_state.tab = tabs[0]
    tab = st.radio("View", tabs, horizontal=True, label_visibility="collapsed", key="tab")
    if tab == tabs[0]:
        page_chat(ds, provider)
    elif tab == tabs[1]:
        page_dashboard(ds)
    elif tab == tabs[2]:
        page_data(ds)
    else:
        page_report(ds)


main()
