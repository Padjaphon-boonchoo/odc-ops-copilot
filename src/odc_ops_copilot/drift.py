"""Release drift across Development -> QA -> Production, and deploy-to-incident correlation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

FLAG_TEXT = {
    "PROD_BEHIND_QA": "QA has a newer tested revision that has waited too long for Production.",
    "QA_SKIPPED": "The live Production revision was never deployed to QA (untested hotfix?).",
    "DEV_STALE": "Development is many revisions ahead of QA and QA has not been refreshed recently.",
}


@dataclass(frozen=True)
class DriftConfig:
    pending_days: float = 3.0
    stale_revisions: int = 5
    stale_days: float = 4.0


def analyze_drift(deploys: pd.DataFrame, as_of: pd.Timestamp, cfg: DriftConfig = DriftConfig()) -> pd.DataFrame:
    rows = []
    for app, g in deploys.sort_values("deployed_at").groupby("app"):
        by_env = {env: e for env, e in g.groupby("env")}
        cur = {env: int(e.revision.iloc[-1]) for env, e in by_env.items()}
        last = {env: e.deployed_at.iloc[-1] for env, e in by_env.items()}
        dev, qa, prod = cur.get("Development"), cur.get("QA"), cur.get("Production")
        flags: list[str] = []
        if qa is not None and prod is not None and qa > prod:
            qa_env = by_env["QA"]
            waiting_since = qa_env[qa_env.revision > prod].deployed_at.min()
            if as_of - waiting_since >= pd.Timedelta(days=cfg.pending_days):
                flags.append("PROD_BEHIND_QA")
        if prod is not None and prod not in set(by_env.get("QA", pd.DataFrame(columns=["revision"])).revision):
            flags.append("QA_SKIPPED")
        if dev is not None and qa is not None and dev - qa >= cfg.stale_revisions:
            if as_of - last["QA"] >= pd.Timedelta(days=cfg.stale_days):
                flags.append("DEV_STALE")
        rows.append(
            dict(
                app=app,
                dev_rev=dev,
                qa_rev=qa,
                prod_rev=prod,
                prod_deployed_at=last.get("Production"),
                qa_deployed_at=last.get("QA"),
                flags=sorted(flags),
                status="DRIFT" if flags else "OK",
                detail=" ".join(FLAG_TEXT[f] for f in sorted(flags)),
            )
        )
    return pd.DataFrame(rows)


def suspect_deploy(deploys: pd.DataFrame, app: str, start: pd.Timestamp, window_hours: int = 3) -> str | None:
    """Most recent Production deploy of `app` in the `window_hours` before an incident started."""
    prod = deploys[(deploys.app == app) & (deploys.env == "Production")]
    hits = prod[(prod.deployed_at <= start) & (prod.deployed_at >= start - pd.Timedelta(hours=window_hours))]
    if hits.empty:
        return None
    row = hits.sort_values("deployed_at").iloc[-1]
    return f"{app} r{int(row.revision)}"
