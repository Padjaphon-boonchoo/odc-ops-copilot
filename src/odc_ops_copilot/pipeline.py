"""Run every detector on one snapshot."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from odc_ops_copilot.anomaly import DetectorConfig, Episode, episodes, score_health
from odc_ops_copilot.drift import DriftConfig, analyze_drift, suspect_deploy
from odc_ops_copilot.sources import TenantSnapshot
from odc_ops_copilot.triage import LogIncident, TemplateMiner, cluster_logs, detect_log_incidents


@dataclass
class OpsReport:
    snapshot: TenantSnapshot
    scored_health: pd.DataFrame
    episodes: list[Episode]
    clustered_logs: pd.DataFrame
    miner: TemplateMiner
    incidents: list[LogIncident]
    drift: pd.DataFrame

    def template_table(self) -> pd.DataFrame:
        g = self.clustered_logs.groupby("cluster")
        table = pd.DataFrame(
            {
                "template": [self.miner.template(c) for c in g.size().index],
                "count": g.size().to_numpy(),
                "apps": g["app"].nunique().to_numpy(),
                "level": g["level"].agg(lambda s: s.mode().iloc[0]).to_numpy(),
                "first_seen": g["ts"].min().to_numpy(),
                "last_seen": g["ts"].max().to_numpy(),
            },
            index=g.size().index,
        )
        return table.sort_values("count", ascending=False)


def run(
    snapshot: TenantSnapshot, detector: DetectorConfig | None = None, drift_cfg: DriftConfig | None = None
) -> OpsReport:
    detector = detector or DetectorConfig()
    drift_cfg = drift_cfg or DriftConfig()
    scored = score_health(snapshot.health, detector)
    eps = episodes(scored, detector)
    for ep in eps:
        ep.suspect_deploy = suspect_deploy(snapshot.deploys, ep.app, ep.start)
    clustered, miner = cluster_logs(snapshot.logs)
    incidents = detect_log_incidents(clustered, miner)
    for inc in incidents:
        inc.suspect_deploy = suspect_deploy(snapshot.deploys, inc.app, inc.start)
    drift = analyze_drift(snapshot.deploys, snapshot.as_of, drift_cfg)
    return OpsReport(snapshot, scored, eps, clustered, miner, incidents, drift)
