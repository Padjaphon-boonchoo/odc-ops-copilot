from pathlib import Path

import pandas as pd
import pytest

from odc_ops_copilot.drift import analyze_drift, suspect_deploy
from odc_ops_copilot.evaluate import evaluate
from odc_ops_copilot.pipeline import run
from odc_ops_copilot.simulator import generate, write_csv
from odc_ops_copilot.sources import CsvSource, MockSource
from odc_ops_copilot.summarize import offline_summary, summarize, ticket_payload
from odc_ops_copilot.triage import TemplateMiner, cluster_runbooks, mask


def test_mask_removes_pii_and_keeps_http_status():
    msg = (
        "[Retry 2/3] HTTP 503 Service Unavailable from X (correlation 3f2b9c1e-1a2b-4c3d-8e9f-0a1b2c3d4e5f) "
        "user somchai@example.com id 42 https://api.example.internal/v1/x/9"
    )
    out = mask(msg)
    assert "example.com" not in out and "3f2b9c1e" not in out and "42" not in out and "https" not in out
    assert out.startswith("HTTP 503 Service Unavailable")
    assert "<GUID>" in out and "<EMAIL>" in out and "<URL>" in out


def test_template_miner_merges_variables_but_not_different_messages():
    m = TemplateMiner()
    a = m.add("Timeout calling REST API SMSGateway after <NUM> ms")
    b = m.add("Timeout calling REST API ERPConnector after <NUM> ms")
    c = m.add("Login failed for user <EMAIL>: invalid credentials")
    assert a == b != c
    assert m.template(a) == "Timeout calling REST API <*> after <NUM> ms"


def test_runbook_vote_uses_members_not_wildcard_template():
    df = pd.DataFrame({"cluster": [0, 0, 0], "masked": ["HTTP 503 Service Unavailable from A"] * 2 + ["odd"]})
    assert cluster_runbooks(df)[0].category == "UPSTREAM_DOWN"


@pytest.fixture(scope="module")
def report():
    return run(MockSource(7).load())


def test_pipeline_finds_injected_incidents(report):
    truth = report.snapshot.truth
    found = {(i.app, i.runbook.category) for i in report.incidents}
    for t in truth.incidents:
        if t.template:
            assert (t.app, truth.template_category[t.template]) in found


def test_deploy_correlation_points_to_the_bad_release(report):
    linked = [t for t in report.snapshot.truth.incidents if t.linked_deploy]
    assert linked
    inc = next(i for i in report.incidents if i.app == linked[0].app and i.runbook.category == "APP_BUG")
    assert inc.suspect_deploy == linked[0].linked_deploy
    assert "deploy" in offline_summary(inc)


def test_drift_matches_ground_truth(report):
    for row in report.drift.itertuples():
        assert set(row.flags) == set(report.snapshot.truth.drift[row.app])


def test_drift_rules_on_handmade_history():
    t = pd.Timestamp
    deploys = pd.DataFrame(
        [
            ("A", "Development", 9, t("2026-01-09"), "d", None),
            ("A", "QA", 3, t("2026-01-02"), "r", "Development"),
            ("A", "Production", 2, t("2026-01-01"), "r", "QA"),
            ("A", "Production", 4, t("2026-01-03"), "r", "Development"),
        ],
        columns=["app", "env", "revision", "deployed_at", "deployed_by", "source_env"],
    )
    flags = analyze_drift(deploys, t("2026-01-10"))["flags"].iloc[0]
    assert flags == ["DEV_STALE", "QA_SKIPPED"]
    assert suspect_deploy(deploys, "A", t("2026-01-03 02:00")) == "A r4"
    assert suspect_deploy(deploys, "A", t("2026-01-03 05:00")) is None


def test_ticket_and_offline_summary_without_key(report, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    inc = report.incidents[0]
    text, mode = summarize(inc)
    assert mode == "offline" and inc.app in text
    payload = ticket_payload(inc)
    assert payload["fields"]["priority"]["name"] in {"Highest", "High", "Medium", "Low"}
    assert "@" not in payload["fields"]["description"]


def test_csv_roundtrip(tmp_path):
    write_csv(generate(3), tmp_path)
    snap = CsvSource(tmp_path).load()
    assert snap.truth is None and len(snap.logs) > 0
    assert run(snap).incidents


def test_csv_source_rejects_missing_columns(tmp_path):
    write_csv(generate(3), tmp_path)
    pd.read_csv(tmp_path / "logs.csv").drop(columns="level").to_csv(tmp_path / "logs.csv", index=False)
    with pytest.raises(ValueError, match="level"):
        CsvSource(tmp_path).load()


def test_benchmark_floor():
    easy = evaluate([1, 2])
    hard = evaluate([1, 2], hard=True)
    assert min(s.anomaly_recall for s in easy) == 1.0
    assert sum(s.v_measure for s in hard) / 2 > 0.95
    assert sum(s.anomaly_precision for s in hard) / 2 > 0.8


def test_streamlit_app_renders():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "ODC Ops Copilot"
    assert len(at.metric) == 4


def test_mask_covers_ips_secrets_usernames_and_tokens():
    msg = (
        "Request from 10.20.30.40:8443 (fe80::1ff:fe23:4567:890a) user=somchai token=abc123SECRET "
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9xyz session 8f3a9c0d1e2b4f5a6b7c failed for user wichai.k "
        "approved by kanya.s"
    )
    out = mask(msg)
    for leaked in ("10.20.30.40", "fe80", "somchai", "abc123SECRET", "eyJhbGci", "8f3a9c0d", "wichai", "kanya"):
        assert leaked not in out, leaked
    assert "<IP>" in out and "<SECRET>" in out and "<USER>" in out and "<TOKEN>" in out
    # ordinary words and HTTP status codes survive
    assert mask("HTTP 503 caused by GetCustomerList") == "HTTP 503 caused by GetCustomerList"


def _multi_env_csv(tmp_path):
    write_csv(generate(3), tmp_path)
    for name in ("health.csv", "logs.csv"):
        df = pd.read_csv(tmp_path / name)
        qa = df.assign(env="QA")
        pd.concat([df, qa]).to_csv(tmp_path / name, index=False)
    return tmp_path


def test_csv_source_filters_to_one_environment(tmp_path):
    folder = _multi_env_csv(tmp_path)
    single = CsvSource(folder).load()
    assert set(single.health.env) == {"Production"} and set(single.logs.env) == {"Production"}
    assert set(single.deploys.env) == {"Development", "QA", "Production"}  # drift needs every env
    report = run(single)  # used to raise on duplicate (app, ts) labels in asfreq("h")
    assert report.incidents
    assert set(CsvSource(folder, env="QA").load().health.env) == {"QA"}
    with pytest.raises(ValueError, match="no rows for env"):
        CsvSource(folder, env="Staging").load()


def test_score_health_rejects_mixed_environments(tmp_path):
    from odc_ops_copilot.anomaly import score_health

    health = pd.read_csv(_multi_env_csv(tmp_path) / "health.csv", parse_dates=["ts"])
    with pytest.raises(ValueError, match="one environment"):
        score_health(health)


def test_app_calls_llm_only_on_click_and_caches(monkeypatch):
    from streamlit.testing.v1 import AppTest

    import odc_ops_copilot.summarize as summ

    calls = []

    def fake_summarize(inc, api_key=None, model="x"):
        calls.append(inc.app)
        return f"LLM note for {inc.app}", "gemini"

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key-for-test")
    monkeypatch.setattr(summ, "summarize", fake_summarize)
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert calls == []  # rendering the queue never calls the LLM
    at.button(key="llm0").click().run()
    assert len(calls) == 1
    at.run()  # plain rerun
    at.button(key="llm0").click().run()  # repeated click reuses the cached summary
    assert len(calls) == 1
    assert any("LLM note" in t.value for t in at.text)


def test_holdout_seeds_are_disjoint_from_tuning_seeds():
    from odc_ops_copilot.evaluate import HOLDOUT_START

    assert HOLDOUT_START > 10
    scores = evaluate([HOLDOUT_START], hard=True)
    assert scores[0].v_measure > 0.95
