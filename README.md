# ODC Ops Copilot

An **Operations & Support copilot for low-code platform telemetry**. It turns raw Production logs, hourly health metrics and release history into a prioritised incident queue. Each incident comes with a runbook, a suspect deploy and a ready-to-file ticket.

[![CI](https://github.com/Padjaphon-boonchoo/odc-ops-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Padjaphon-boonchoo/odc-ops-copilot/actions/workflows/ci.yml) [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://odc-ops-copilot.streamlit.app)

**Live demo:** https://odc-ops-copilot.streamlit.app (synthetic tenant; toggle *Hard mode* in the sidebar)

> Built around the day-to-day work of an L1/L2 support team on a low-code platform such as OutSystems Developer Cloud (ODC). Which error pattern just exploded? Did yesterday's release cause it? Is Production behind QA?
>
> **All data is synthetic.** The project never connects to any platform tenant and contains no customer code or data. It is an independent personal project and is not affiliated with or endorsed by OutSystems.

## What it does

```mermaid
flowchart LR
    SRC["DataSource<br/>MockSource (synthetic) · CsvSource"] --> H["Hourly health<br/>requests · error rate · p95"]
    SRC --> L["Production logs"]
    SRC --> D["Deploy history<br/>Dev → QA → Prod"]
    H --> A["Seasonal robust anomaly detector<br/>same-hour median/MAD + effect-size gates"]
    L --> M["PII masking → Drain-style template mining"]
    M --> B["Burst detection per app × template<br/>+ runbook category vote"]
    D --> R["Release drift rules"]
    D --> C["Deploy ↔ incident correlation (3h window)"]
    A --> C
    B --> C
    C --> Q["Prioritised incident queue (P1–P4)<br/>offline or Gemini summary · Jira-style ticket JSON"]
    R --> Q
```

| Module | Ops question it answers |
|---|---|
| `triage.py` | Which error *pattern* is spiking, in which app, how far above normal, and what does the runbook say? |
| `anomaly.py` | Is error rate, latency or traffic abnormal *for this hour of the day*? |
| `drift.py` | Is Production waiting on a tested QA revision? Was a hotfix pushed to Prod without QA? Is QA stale? Which deploy came right before this incident? |
| `summarize.py` | On-call note + ticket payload. Only masked text (see *Design notes*) is sent to the LLM. |
| `simulator.py` | A 6-app, 14-day fictional tenant with injected incidents, drift scenarios and a bad release, all recorded as ground truth. |

## Benchmark (`uv run odc-ops-eval --seeds 10 --holdout 10`)

Every detector is scored against the simulator's ground truth. The **hard** tenant has incidents 2–3× smaller and as short as 1 hour, at any time of day including weekends. It also has 2.5× more background noise, a look-alike `HTTP 502` template, and `[Retry n/3]` prefixes that shift every token.

Thresholds and the ablation below were tuned while looking at seeds 1–10, so those numbers are optimistic. Seeds 101–110 were never used for tuning and are the fairer estimate.

| Metric (mean over 10 seeds) | Easy · tuning 1–10 | Easy · held-out 101–110 | Hard · tuning 1–10 | Hard · held-out 101–110 |
|---|---|---|---|---|
| Log clustering V-measure (vs true templates) | 1.000 | 1.000 | 1.000 | 1.000 |
| Runbook category accuracy (per log line)* | 100.0% | 100.0% | 100.0% | 100.0% |
| Log-burst incident recall / precision | 100.0% / 100.0% | 100.0% / 100.0% | 98.3% / 100.0% | 96.7% / 100.0% |
| Health anomaly recall (7 injected incidents) | 100.0% | 100.0% | 87.1% | 84.3% |
| Health anomaly episode precision | 100.0% | 96.5% | 95.7% | 95.4% |
| Mean detection delay (hours) | 0.00 | 0.00 | 0.06 | 0.04 |
| Deploy → incident link correct | 100.0% | 100.0% | 98.3% | 96.6% |
| Release drift flags exact match (per app) | 100.0% | 100.0% | 100.0% | 100.0% |
| Pipeline runtime per tenant | 0.14 s | 0.14 s | 0.14 s | 0.14 s |

\* **Runbook accuracy is 100% by construction:** the runbook regexes were written against the simulator's own ten message templates, so this row only shows that clustering keeps the keywords. It says nothing about unseen real-world messages.

### What the hard tenant taught me (ablation, tuning seeds 1–10)

| Change | Hard V-measure | Hard category accuracy | Anomaly precision |
|---|---|---|---|
| First version: z-score alone, mask every number, classify the wildcard template | 0.901 | 84.7% | 20% (easy tenant) |
| + effect-size gates (≥ 8 excess failed requests, p95 ≥ 1.5× baseline, one-hour blips need z ≥ 6) | 0.901 | 84.7% | 100% (easy) / 95.7% (hard) |
| + strip leading `[tag]` prefixes before template mining | 0.975 | 84.7% | 95.7% |
| + keep HTTP status codes, category by majority vote over members | **1.000** | **100%** | 95.7% |

- **Quiet hours fool z-scores.** One failed request out of 300 at 3 a.m. looks extreme. Every alert now needs a practical effect size as well as statistical surprise.
- **Prefixes break positional template mining.** `[Retry 2/3]` moved every token, so different errors with the same prefix fell into one bucket.
- **Masking can delete meaning.** Replacing `503`/`502` with `<NUM>` merged two upstream errors into one cluster, and the wildcard template lost the keyword the runbook needed.

**Honest limits:** the log templates come from a generator, so clustering scores are an upper bound, and every number above is on synthetic data. Real platform logs have stack traces, multi-line messages and far more templates. What the hard tenant still misses is mostly subtle latency spikes (1.6×) and 1-hour error spikes at night.

## Quickstart

```zsh
uv sync
uv run pytest -q                       # 17 tests incl. Streamlit render tests
uv run odc-ops-eval --seeds 10 --holdout 10   # benchmark tables above (tuning + held-out seeds)
uv run streamlit run app.py            # incident queue, health charts, templates, release drift
uv run odc-ops-simulate --out data/sample --hard   # write a synthetic tenant as CSV
```

Optional LLM summaries: `uv sync --extra llm`, then set `GEMINI_API_KEY` (env var or `.streamlit/secrets.toml`). The app shows the deterministic offline note by default and only calls Gemini when you click **Write summary** on an incident; the result is cached for that incident, so reruns do not call the API again. Without a key, everything runs offline.

Example offline note (seed 7, the injected bad release):

```text
P1 APP_BUG in InventoryHub: 183 ERROR lines between 2026-11-26 11:00–14:59 (peak 58/h, 116x the normal rate).
Pattern: Null reference in server action <*> object reference not set to an instance of an object (request <GUID>)
Likely cause: Code defect in a server action, frequently introduced by a recent release.
Started within 3h of Production deploy InventoryHub r10: treat it as the first suspect.
Suggested action: Compare with the previous revision; roll back Production if it started after a deploy; add a null check and a regression test.
```

## Bring your own data

Detectors only see a `TenantSnapshot`. To use other data, return three frames with these columns (`CsvSource` does it from files). Health and log rows are filtered to one environment (`CsvSource(folder, env="Production")` by default, or the *Environment* box in the app); deploys keep every environment for release-drift analysis.

| File | Columns |
|---|---|
| `health.csv` | `app, env, ts, requests, errors, error_rate, p95_ms` (one row per app per hour) |
| `logs.csv` | `ts, app, env, level, message` |
| `deploys.csv` | `app, env, revision, deployed_at, deployed_by, source_env` |

A live platform adapter is deliberately **not** included. Only connect one where you are authorised to, and never upload real customer logs into a public demo.

## Design notes

- **No look-ahead.** Anomaly baselines use only previous days (same hour of day, up to 7 days, at least 3).
- **Noise-aware scale.** The scale is MAD with a floor: binomial noise for error rate, Poisson noise for traffic, 10% for latency.
- **Best-effort masking, not a PII guarantee.** Before clustering, regexes replace URLs, GUIDs, e-mails, IPv4/IPv6 addresses, `token=`/`password=`/`Bearer` values, `user=`/`for user x`/`by first.last` usernames, long letter+digit tokens (16+ chars) and numbers. Names in free text, phone numbers in odd formats, addresses and anything else are **not** detected. The LLM prompt contains only these masked templates/samples and aggregate counts, so review the masks before pointing it at real logs.
- **Tickets are built, never sent.** `ticket_payload()` returns a Jira-style `POST /rest/api/2/issue` body.
