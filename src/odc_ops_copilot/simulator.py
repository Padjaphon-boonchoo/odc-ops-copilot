"""Synthetic low-code tenant: hourly health metrics, Production error logs and release history.

Everything here is fictional (app names, users, endpoints). Incidents and release-drift scenarios are injected
on purpose and recorded as ground truth, so every detector in this package can be scored.
"""

from __future__ import annotations

import argparse
import random
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2026-11-16 00:00:00")  # a Monday
DAYS = 14
ENVS = ("Development", "QA", "Production")


@dataclass(frozen=True)
class AppProfile:
    name: str
    base_requests: float  # requests per hour at the daily peak
    base_error_rate: float
    base_p95_ms: float
    dev_cadence_days: float  # average gap between Development publishes
    drift: frozenset[str]  # injected release-drift flags (ground truth)


APPS: tuple[AppProfile, ...] = (
    AppProfile("CustomerPortal", 4200, 0.004, 380, 1.0, frozenset()),
    AppProfile("ClaimsBackoffice", 1500, 0.006, 520, 1.0, frozenset({"PROD_BEHIND_QA"})),
    AppProfile("FieldServiceMobile", 2600, 0.005, 450, 1.0, frozenset({"QA_SKIPPED"})),
    AppProfile("HRSelfService", 900, 0.003, 300, 0.6, frozenset({"DEV_STALE"})),
    AppProfile("InventoryHub", 1800, 0.005, 410, 1.0, frozenset()),
    AppProfile("PaymentGateway", 3100, 0.002, 260, 0.45, frozenset({"PROD_BEHIND_QA", "DEV_STALE"})),
)

# id -> (level, message pattern, category)
TEMPLATES: dict[str, tuple[str, str, str]] = {
    "T01": ("ERROR", "Timeout calling REST API {api} after {ms} ms (endpoint {url})", "INTEGRATION_TIMEOUT"),
    "T02": (
        "ERROR",
        "Database command timeout while executing aggregate Get{entity}List in screen {screen}",
        "DB_TIMEOUT",
    ),
    "T03": (
        "ERROR",
        "Null reference in server action {action}: object reference not set to an instance of an object "
        "(request {guid})",
        "APP_BUG",
    ),
    "T04": ("WARN", "Login failed for user {email}: invalid credentials", "AUTH_FAILURE"),
    "T05": (
        "ERROR",
        "External library {lib} action {action} exceeded the 95s execution limit (trace {guid})",
        "EXTLIB_TIMEOUT",
    ),
    "T06": ("ERROR", "HTTP 503 Service Unavailable from {api} (correlation {guid})", "UPSTREAM_DOWN"),
    "T07": ("ERROR", "Unique constraint violation on entity {entity} (Id={id})", "DATA_INTEGRITY"),
    "T08": ("WARN", "Session expired for user {email} after {mins} minutes idle", "SESSION"),
    "T09": ("ERROR", "Out of memory in external library {lib} (requested {mb} MB)", "EXTLIB_MEMORY"),
    # hard mode only: looks almost like T06 once numbers are masked, but is a different template
    "T10": ("ERROR", "HTTP 502 Bad Gateway from {api} (correlation {guid})", "UPSTREAM_DOWN"),
}

BACKGROUND_MIX = {"T01": 0.2, "T04": 0.35, "T07": 0.15, "T08": 0.25, "T02": 0.05}
BACKGROUND_MIX_HARD = {
    "T01": 0.15,
    "T04": 0.25,
    "T07": 0.1,
    "T08": 0.2,
    "T02": 0.1,
    "T10": 0.1,
    "T03": 0.05,
    "T06": 0.05,
}

APIS = ("CoreBankingAPI", "AddressLookup", "SMSGateway", "ERPConnector", "PartnerPricing")
ENTITIES = ("Customer", "Claim", "Order", "Employee", "Product", "Invoice")
SCREENS = ("Dashboard", "ClaimDetail", "OrderList", "Approvals", "StockOverview", "Checkout")
ACTIONS = ("SubmitClaim", "SyncInventory", "CalculatePremium", "CreateOrder", "ApproveLeave", "CapturePayment")
LIBS = ("PdfToolkit", "ImageResizer", "TaxEngine", "ExcelExporter")


@dataclass(frozen=True)
class Incident:
    app: str
    kind: str  # ERROR_SPIKE | LATENCY_SPIKE | TRAFFIC_DROP
    start: pd.Timestamp
    hours: int
    template: str | None  # log template emitted during the incident
    linked_deploy: str | None = None  # "app r<rev>" when a Production deploy caused it

    @property
    def end(self) -> pd.Timestamp:
        return self.start + pd.Timedelta(hours=self.hours - 1)


@dataclass
class GroundTruth:
    incidents: list[Incident]
    drift: dict[str, frozenset[str]]
    template_category: dict[str, str] = field(default_factory=lambda: {k: v[2] for k, v in TEMPLATES.items()})


@dataclass
class SyntheticTenant:
    health: pd.DataFrame  # app, env, ts, requests, errors, error_rate, p95_ms
    logs: pd.DataFrame  # ts, app, env, level, message, template_id (truth)
    deploys: pd.DataFrame  # app, env, revision, deployed_at, deployed_by, source_env
    as_of: pd.Timestamp
    truth: GroundTruth


def _at(day: float, hour: int) -> pd.Timestamp:
    return START + pd.Timedelta(days=int(day), hours=hour)


# ---------------------------------------------------------------- releases


def _release_history(rng: random.Random) -> tuple[pd.DataFrame, dict[str, pd.Timestamp]]:
    """Dev publishes often; QA and Production get promotions. Drift scenarios change the promotion schedule."""
    rows: list[dict] = []
    deploy_hooks: dict[str, pd.Timestamp] = {}
    for app in APPS:
        # Development publishes during working hours
        dev: list[tuple[pd.Timestamp, int]] = []
        t, rev = 0.3, 0
        while t < 13.6:
            rev += 1
            ts = _at(t, rng.randint(9, 17)) + pd.Timedelta(minutes=rng.randint(0, 59))
            dev.append((ts, rev))
            t += app.dev_cadence_days * rng.uniform(0.7, 1.3)

        qa_days = [2, 5, 9, 12]
        prod_days = [3, 6, 10, 12]
        if "DEV_STALE" in app.drift:
            qa_days = [d for d in qa_days if d <= (9 if "PROD_BEHIND_QA" in app.drift else 5)]
        if "PROD_BEHIND_QA" in app.drift:
            prod_days = [3, 6]

        def latest(history: list[tuple[pd.Timestamp, int]], before: pd.Timestamp) -> int | None:
            revs = [r for ts, r in history if ts < before]
            return revs[-1] if revs else None

        qa: list[tuple[pd.Timestamp, int]] = []
        for d in qa_days:
            ts = _at(d, 11)
            r = latest(dev, ts)
            if r is not None and (not qa or r > qa[-1][1]):
                qa.append((ts, r))
        prod: list[tuple[pd.Timestamp, int, str]] = []
        for d in prod_days:
            # releases go out after hours, except one InventoryHub mid-morning release (the risky one)
            hour = 10 if (app.name == "InventoryHub" and d == 10) else 18
            ts = _at(d, hour)
            r = latest(qa, ts)
            if r is not None and (not prod or r > prod[-1][1]):
                prod.append((ts, r, "QA"))
                if app.name == "InventoryHub" and d == 10:
                    deploy_hooks["InventoryHub"] = ts

        if "QA_SKIPPED" in app.drift:
            # urgent hotfix published in Dev and pushed straight to Production
            hot_ts = _at(12, 15)
            rev = max(r for _, r in dev) + 1
            dev.append((hot_ts, rev))
            dev.sort()
            prod.append((_at(12, 19), rev, "Development"))

        team = f"{app.name[:3].lower()}.dev"
        rows += [
            dict(app=app.name, env="Development", revision=r, deployed_at=ts, deployed_by=team, source_env=None)
            for ts, r in dev
        ]
        rows += [
            dict(
                app=app.name, env="QA", revision=r, deployed_at=ts, deployed_by="release.mgr", source_env="Development"
            )
            for ts, r in qa
        ]
        rows += [
            dict(app=app.name, env="Production", revision=r, deployed_at=ts, deployed_by="release.mgr", source_env=src)
            for ts, r, src in prod
        ]
    df = pd.DataFrame(rows).sort_values(["app", "deployed_at"]).reset_index(drop=True)
    df["revision"] = df["revision"].astype(int)
    return df, deploy_hooks


# ---------------------------------------------------------------- incidents


def _plan_incidents(
    rng: random.Random, deploys: pd.DataFrame, hooks: dict[str, pd.Timestamp], hard: bool
) -> list[Incident]:
    plan = [
        ("CustomerPortal", "ERROR_SPIKE", "T01"),
        ("ClaimsBackoffice", "LATENCY_SPIKE", "T02"),
        ("FieldServiceMobile", "TRAFFIC_DROP", None),
        ("InventoryHub", "ERROR_SPIKE", "T03"),
        ("PaymentGateway", "ERROR_SPIKE", "T06"),
        ("HRSelfService", "LATENCY_SPIKE", "T05"),
        ("CustomerPortal", "ERROR_SPIKE", "T09"),
    ]
    used: dict[str, list[int]] = {}
    incidents = []
    for app, kind, tpl in plan:
        if app in hooks:
            start = hooks[app].floor("h") + pd.Timedelta(hours=1)
            prod = deploys[(deploys.app == app) & (deploys.env == "Production") & (deploys.deployed_at == hooks[app])]
            link = f"{app} r{int(prod.revision.iloc[0])}"
        else:
            while True:  # week 2, not overlapping other incidents of the same app (easy: weekdays only)
                day = rng.randint(8, 13)
                if not hard and _at(day, 0).day_of_week >= 5:
                    continue
                if all(abs(day - d) > 1 for d in used.get(app, [])):
                    break
            used.setdefault(app, []).append(day)
            start = _at(day, rng.randint(1, 20) if hard else rng.randint(9, 14))
            link = None
        incidents.append(Incident(app, kind, start, rng.randint(1, 3) if hard else rng.randint(2, 4), tpl, link))
    return incidents


# ---------------------------------------------------------------- telemetry


def _fill(pattern: str, rng: random.Random) -> str:
    api = rng.choice(APIS)
    return pattern.format(
        api=api,
        ms=rng.choice([30000, 45000, 60000]) + rng.randint(0, 900),
        url=f"https://{api.lower()}.example.internal/v{rng.randint(1, 3)}/{rng.choice(ENTITIES).lower()}s/"
        f"{rng.randint(1000, 99999)}",
        entity=rng.choice(ENTITIES),
        screen=rng.choice(SCREENS),
        action=rng.choice(ACTIONS),
        guid=str(uuid.UUID(int=rng.getrandbits(128))),
        email=f"user{rng.randint(100, 9999)}@example.com",
        lib=rng.choice(LIBS),
        id=rng.randint(1, 500000),
        mins=rng.choice([20, 30, 60]),
        mb=rng.choice([512, 768, 1024, 1536]),
    )


def generate(seed: int = 7, hard: bool = False) -> SyntheticTenant:
    """`hard=True`: smaller, shorter incidents at any hour (weekends too), 2.5x background noise, a look-alike
    upstream template, and retry prefixes that change a message's token count."""
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    deploys, hooks = _release_history(rng)
    incidents = _plan_incidents(rng, deploys, hooks, hard)
    hours = pd.date_range(START, periods=DAYS * 24, freq="h")
    hod = hours.hour.to_numpy()
    daily = 0.35 + 0.65 * np.exp(-(((hod - 13) / 4.5) ** 2))
    weekly = np.where(hours.day_of_week.to_numpy() >= 5, 0.6, 1.0)

    health_rows, log_rows = [], []
    mix = BACKGROUND_MIX_HARD if hard else BACKGROUND_MIX
    bg_ids, bg_p = list(mix), np.array(list(mix.values()))
    for app in APPS:
        load = daily * weekly
        req_mult = np.ones(len(hours))
        err_mult = np.ones(len(hours))
        lat_mult = np.ones(len(hours))
        burst_tpl: list[str | None] = [None] * len(hours)
        for inc in (i for i in incidents if i.app == app.name):
            idx = np.where((hours >= inc.start) & (hours <= inc.end))[0]
            if inc.kind == "ERROR_SPIKE":
                err_mult[idx] = rng.uniform(3, 6) if hard else rng.uniform(8, 14)
            elif inc.kind == "LATENCY_SPIKE":
                lat_mult[idx] = rng.uniform(1.6, 2.2) if hard else rng.uniform(2.5, 4.0)
                err_mult[idx] = 2.0
            else:
                req_mult[idx] = 0.3 if hard else 0.15
            for i in idx:
                burst_tpl[i] = inc.template

        requests = nrng.poisson(app.base_requests * load * req_mult).clip(min=1)
        rate = np.clip(app.base_error_rate * err_mult * nrng.normal(1, 0.15, len(hours)), 0, 0.5)
        errors = nrng.binomial(requests, rate)
        p95 = app.base_p95_ms * (1 + 0.25 * load) * lat_mult * nrng.lognormal(0, 0.08, len(hours))
        for i, ts in enumerate(hours):
            health_rows.append(
                dict(
                    app=app.name,
                    env="Production",
                    ts=ts,
                    requests=int(requests[i]),
                    errors=int(errors[i]),
                    error_rate=errors[i] / requests[i],
                    p95_ms=round(p95[i], 1),
                )
            )
            # background noise: a few unrelated errors and warnings per day
            n_bg = nrng.poisson((2.0 if hard else 0.8) * load[i])
            for tpl in nrng.choice(bg_ids, size=n_bg, p=bg_p):
                log_rows.append(_log(rng, ts, app.name, tpl, hard))
            if burst_tpl[i]:
                for _ in range(int(nrng.integers(6, 30) if hard else nrng.integers(25, 90))):
                    log_rows.append(_log(rng, ts, app.name, burst_tpl[i], hard))

    logs = pd.DataFrame(log_rows).sort_values("ts").reset_index(drop=True)
    health = pd.DataFrame(health_rows)
    truth = GroundTruth(incidents=incidents, drift={a.name: a.drift for a in APPS})
    return SyntheticTenant(health, logs, deploys, START + pd.Timedelta(days=DAYS), truth)


def _log(rng: random.Random, hour: pd.Timestamp, app: str, tpl: str, hard: bool = False) -> dict:
    level, pattern, _ = TEMPLATES[tpl]
    ts = hour + pd.Timedelta(seconds=rng.randint(0, 3599))
    message = _fill(pattern, rng)
    if hard and level == "ERROR" and rng.random() < 0.25:
        message = f"[Retry {rng.randint(1, 3)}/3] {message}"
    return dict(ts=ts, app=app, env="Production", level=level, message=message, template_id=tpl)


def write_csv(tenant: SyntheticTenant, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    tenant.health.to_csv(folder / "health.csv", index=False)
    tenant.logs.drop(columns="template_id").to_csv(folder / "logs.csv", index=False)
    tenant.deploys.to_csv(folder / "deploys.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a synthetic tenant as CSV files")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("data/sample"))
    parser.add_argument("--hard", action="store_true", help="noisier tenant with subtler incidents")
    args = parser.parse_args()
    tenant = generate(args.seed, args.hard)
    write_csv(tenant, args.out)
    print(
        f"wrote {len(tenant.health)} health rows, {len(tenant.logs)} log lines, "
        f"{len(tenant.deploys)} deploys to {args.out}"
    )


if __name__ == "__main__":
    main()
