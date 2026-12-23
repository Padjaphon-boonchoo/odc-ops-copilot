"""Streamlit console: uv run streamlit run app.py"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from odc_ops_copilot.pipeline import OpsReport, run
from odc_ops_copilot.sources import CsvSource, MockSource
from odc_ops_copilot.summarize import offline_summary, summarize, ticket_payload

st.set_page_config(page_title="ODC Ops Copilot", layout="wide")


@st.cache_data(show_spinner="Analysing tenant…")
def load_mock(seed: int, hard: bool) -> OpsReport:
    return run(MockSource(seed, hard).load())


def load_csv(files: dict[str, bytes], env: str) -> OpsReport:
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in files.items():
            Path(tmp, name).write_bytes(data)
        return run(CsvSource(Path(tmp), env=env).load())


def incident_key(inc) -> str:
    """Stable per-incident key, so a summary survives reruns and is never shown for another incident."""
    return f"sum::{inc.app}::{inc.cluster}::{inc.start:%Y%m%d%H}::{inc.count}"


def gemini_key() -> str | None:
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:  # no secrets.toml: summarize() still falls back to the env var
        return None


with st.sidebar:
    st.header("Data source")
    mode = st.radio("Source", ["Synthetic tenant", "Upload CSVs"], label_visibility="collapsed")
    if mode == "Synthetic tenant":
        hard = st.toggle("Hard mode (subtle incidents, more noise)", value=False)
        seed = st.number_input("Seed", 1, 999, 7)
        report = load_mock(int(seed), hard)
    else:
        st.caption("health.csv, logs.csv, deploys.csv: see README for columns")
        ups = st.file_uploader("CSV files", type="csv", accept_multiple_files=True)
        env = st.text_input("Environment to analyse (health/logs rows)", value="Production")
        files = {u.name: u.getvalue() for u in ups or []}
        if not {"health.csv", "logs.csv", "deploys.csv"} <= files.keys():
            st.info("Upload all three files to start.")
            st.stop()
        try:
            report = load_csv(files, env)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
    st.caption("All data in synthetic mode is fictional. No platform connection is made.")

snap = report.snapshot
st.title("ODC Ops Copilot")
st.caption(
    f"Snapshot as of {snap.as_of:%Y-%m-%d %H:%M} · {snap.health.app.nunique()} apps · "
    f"{len(snap.logs):,} log lines · {len(snap.deploys)} deployments"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Log incidents",
    len(report.incidents),
    f"{sum(i.priority == 'P1' for i in report.incidents)} × P1",
    delta_color="off",
)
c2.metric("Health anomalies", len(report.episodes))
c3.metric("Apps with release drift", int((report.drift.status == "DRIFT").sum()))
c4.metric(
    "Incidents right after a deploy",
    sum(bool(i.suspect_deploy) for i in report.incidents) + sum(bool(e.suspect_deploy) for e in report.episodes),
)

tab_inc, tab_health, tab_tpl, tab_drift = st.tabs(["Incident queue", "Health", "Log templates", "Release drift"])

with tab_inc:
    if not report.incidents:
        st.success("No log bursts detected.")
    for k, inc in enumerate(report.incidents):
        title = (
            f"{inc.priority} · {inc.app} · {inc.runbook.category} · {inc.count} lines · "
            f"{inc.start:%a %d %b %H:%M}" + (f" · after deploy {inc.suspect_deploy}" if inc.suspect_deploy else "")
        )
        with st.expander(title, expanded=k == 0):
            # The LLM is only called on an explicit click, once per incident; reruns reuse the cached text.
            # Until then the deterministic offline note is shown (no network call).
            skey = incident_key(inc)
            if st.button("Write summary (Gemini if key set)", key=f"llm{k}") and skey not in st.session_state:
                with st.spinner("Writing summary…"):
                    st.session_state[skey] = summarize(inc, api_key=gemini_key())
            text, used = st.session_state.get(skey, (offline_summary(inc), "offline"))
            st.caption(f"summary mode: {used}")
            st.text(text)
            st.markdown("**Sample (masked) messages**")
            for s in inc.samples:
                st.code(s, language=None)
            payload = ticket_payload(inc, summary_text=text)
            st.download_button(
                "Download ticket JSON",
                json.dumps(payload, indent=2, ensure_ascii=False),
                file_name=f"ticket_{inc.app}_{inc.start:%Y%m%d%H}.json",
                key=f"dl{k}",
            )

with tab_health:
    app = st.selectbox("App", sorted(report.scored_health.app.unique()))
    metric = st.radio("Metric", ["error_rate", "p95_ms", "requests"], horizontal=True)
    g = report.scored_health[report.scored_health.app == app]
    fig = go.Figure()
    fig.add_scatter(x=g.ts, y=g[metric], name=metric, line=dict(width=1.5))
    fig.add_scatter(x=g.ts, y=g[f"base_{metric}"], name="seasonal baseline", line=dict(width=1, dash="dot"))
    # only hours inside reported episodes (mild one-hour blips are filtered out by the detector)
    in_episode = pd.Series(False, index=g.index)
    for e in (e for e in report.episodes if e.app == app):
        in_episode |= g.ts.between(e.start, e.end)
    flagged = g[g[f"flag_{metric}"] & in_episode]
    fig.add_scatter(
        x=flagged.ts, y=flagged[metric], mode="markers", name="anomaly", marker=dict(size=9, color="#d62728")
    )
    for _, d in snap.deploys[(snap.deploys.app == app) & (snap.deploys.env == "Production")].iterrows():
        fig.add_vline(x=d.deployed_at, line=dict(color="gray", width=1, dash="dash"))
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h"),
        title=f"{app}: {metric} (dashed lines = Production deploys)",
    )
    st.plotly_chart(fig, width="stretch")
    eps = [e for e in report.episodes if e.app == app]
    st.dataframe(pd.DataFrame([vars(e) for e in eps]) if eps else pd.DataFrame(), width="stretch")

with tab_tpl:
    st.caption(
        "Messages after masking (URLs, GUIDs, e-mails, IPs, key=value secrets, user=/by-user names, long tokens, "
        "numbers) and template mining. <*> = variable part."
    )
    st.dataframe(report.template_table(), width="stretch")

with tab_drift:
    d = report.drift.copy()
    d["flags"] = d["flags"].map(", ".join)
    st.dataframe(
        d[["app", "dev_rev", "qa_rev", "prod_rev", "status", "flags", "detail", "prod_deployed_at"]],
        width="stretch",
        hide_index=True,
    )
