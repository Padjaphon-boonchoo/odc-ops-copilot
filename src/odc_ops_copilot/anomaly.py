"""Health anomaly detection with a seasonal robust baseline (no look-ahead).

For each app, metric and hour t, the baseline is the median of the same hour-of-day over the previous
`lookback_days` days, and the scale is 1.4826 x MAD with a floor that reflects the metric's own noise:
binomial noise for error rate, Poisson noise for request count, 10% for p95 latency.
A z-score alone over-alerts on quiet hours (1 error in 300 requests looks extreme), so every alert also needs
a practical effect size: enough excess failed requests, a big enough latency ratio, or a deep traffic drop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DetectorConfig:
    lookback_days: int = 7
    min_history_days: int = 3
    z_threshold: float = 4.0
    drop_ratio: float = 0.4  # traffic must also fall below 40% of baseline
    min_excess_errors: int = 8  # error-rate alerts need this many failed requests above the baseline
    min_latency_ratio: float = 1.5  # latency alerts need p95 >= 1.5x baseline
    merge_gap_hours: int = 2
    single_hour_min_z: float = 6.0  # a one-hour blip is only reported when it is extreme


@dataclass
class Episode:
    app: str
    start: pd.Timestamp
    end: pd.Timestamp
    metrics: list[str]
    peak_z: float
    suspect_deploy: str | None = None


def _seasonal_baseline(series: pd.Series, cfg: DetectorConfig) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Median and MAD of the same hour on previous days. `series` is hourly and indexed by timestamp."""
    lags = [series.shift(24 * d) for d in range(1, cfg.lookback_days + 1)]
    hist = pd.concat(lags, axis=1)
    med = hist.median(axis=1, skipna=True)
    mad = hist.sub(med, axis=0).abs().median(axis=1, skipna=True)
    count = hist.notna().sum(axis=1)
    return med, mad, count


def score_health(health: pd.DataFrame, cfg: DetectorConfig = DetectorConfig()) -> pd.DataFrame:
    """Return the health frame with baseline/z columns and a boolean `flag_<metric>` per metric.

    Expects one row per (app, hour), i.e. a single environment; filter first (see `CsvSource.env`).
    """
    dupes = health.duplicated(["app", "ts"])
    if dupes.any():
        envs = sorted(health["env"].dropna().unique()) if "env" in health else []
        raise ValueError(
            f"health has {int(dupes.sum())} duplicate (app, ts) rows; score one environment at a time "
            f"(envs present: {envs})"
        )
    out = []
    for app, g in health.sort_values("ts").groupby("app"):
        g = g.set_index("ts").asfreq("h")
        g["app"] = app
        enough = None
        for metric in ("error_rate", "p95_ms", "requests"):
            med, mad, count = _seasonal_baseline(g[metric], cfg)
            if metric == "error_rate":
                floor = np.sqrt(med.clip(lower=1e-4) * (1 - med) / g["requests"].clip(lower=1))
            elif metric == "requests":
                floor = np.maximum(np.sqrt(med), 0.1 * med)
            else:
                floor = 0.1 * med
            scale = np.maximum(1.4826 * mad, floor)
            z = (g[metric] - med) / scale
            enough = count >= cfg.min_history_days
            g[f"base_{metric}"] = med
            g[f"z_{metric}"] = z.where(enough)
            if metric == "requests":
                flag = (z <= -cfg.z_threshold) & (g[metric] < cfg.drop_ratio * med)
            elif metric == "error_rate":
                excess = g["errors"] - med * g["requests"]
                flag = (z >= cfg.z_threshold) & (excess >= cfg.min_excess_errors)
            else:
                flag = (z >= cfg.z_threshold) & (g[metric] >= cfg.min_latency_ratio * med)
            g[f"flag_{metric}"] = flag & enough
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


METRICS = ("error_rate", "p95_ms", "requests")


def episodes(scored: pd.DataFrame, cfg: DetectorConfig = DetectorConfig()) -> list[Episode]:
    """Group flagged hours per app into episodes (gaps up to merge_gap_hours are bridged)."""
    result: list[Episode] = []
    for app, g in scored.groupby("app"):
        flagged = g[g[[f"flag_{m}" for m in METRICS]].any(axis=1)].sort_values("ts")
        current: list[pd.Series] = []
        for _, row in flagged.iterrows():
            if current and row.ts - current[-1].ts > pd.Timedelta(hours=cfg.merge_gap_hours):
                result.append(_episode(app, current))
                current = []
            current.append(row)
        if current:
            result.append(_episode(app, current))
    kept = [e for e in result if e.end > e.start or e.peak_z >= cfg.single_hour_min_z]
    return sorted(kept, key=lambda e: e.start)


def _episode(app: str, rows: list[pd.Series]) -> Episode:
    metrics = sorted({m for r in rows for m in METRICS if r[f"flag_{m}"]})
    peak = max(abs(r[f"z_{m}"]) for r in rows for m in METRICS if r[f"flag_{m}"])
    return Episode(app, rows[0].ts, rows[-1].ts, metrics, round(float(peak), 1))
