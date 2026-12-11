"""Data sources. Every detector reads a `TenantSnapshot`; where it came from is swappable.

- `MockSource`: synthetic tenant with ground truth (default, no credentials, no customer data).
- `CsvSource`: three CSV files with the columns below, e.g. exported from your own monitoring stack.
- A live platform adapter only has to return the same three frames; none is shipped here on purpose.

health.csv : app, env, ts, requests, errors, error_rate, p95_ms   (one row per app per hour)
logs.csv   : ts, app, env, level, message
deploys.csv: app, env, revision, deployed_at, deployed_by, source_env
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from odc_ops_copilot.simulator import GroundTruth, generate

HEALTH_COLS = ["app", "env", "ts", "requests", "errors", "error_rate", "p95_ms"]
LOG_COLS = ["ts", "app", "env", "level", "message"]
DEPLOY_COLS = ["app", "env", "revision", "deployed_at", "deployed_by", "source_env"]


@dataclass
class TenantSnapshot:
    health: pd.DataFrame
    logs: pd.DataFrame
    deploys: pd.DataFrame
    as_of: pd.Timestamp
    truth: GroundTruth | None = None


class DataSource(Protocol):
    def load(self) -> TenantSnapshot: ...


def _check(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")


@dataclass
class MockSource:
    seed: int = 7
    hard: bool = False

    def load(self) -> TenantSnapshot:
        t = generate(self.seed, self.hard)
        return TenantSnapshot(t.health, t.logs, t.deploys, t.as_of, t.truth)


@dataclass
class CsvSource:
    folder: Path

    def load(self) -> TenantSnapshot:
        health = pd.read_csv(self.folder / "health.csv", parse_dates=["ts"])
        logs = pd.read_csv(self.folder / "logs.csv", parse_dates=["ts"])
        deploys = pd.read_csv(self.folder / "deploys.csv", parse_dates=["deployed_at"])
        for df, cols, name in (
            (health, HEALTH_COLS, "health.csv"),
            (logs, LOG_COLS, "logs.csv"),
            (deploys, DEPLOY_COLS, "deploys.csv"),
        ):
            _check(df, cols, name)
        as_of = max(health.ts.max() + pd.Timedelta(hours=1), logs.ts.max(), deploys.deployed_at.max())
        return TenantSnapshot(health, logs, deploys, as_of)
