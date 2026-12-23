"""Score every detector against the synthetic ground truth, over one or more seeds."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import homogeneity_completeness_v_measure

from odc_ops_copilot.pipeline import OpsReport, run
from odc_ops_copilot.sources import MockSource
from odc_ops_copilot.triage import cluster_runbooks


@dataclass
class Scores:
    homogeneity: float
    completeness: float
    v_measure: float
    category_accuracy: float
    templates_found: int
    templates_true: int
    incident_recall: float
    incident_precision: float
    incident_template_match: float
    anomaly_recall: float
    anomaly_precision: float
    detection_delay_h: float
    deploy_link_correct: float
    drift_app_accuracy: float
    runtime_s: float


def _overlaps(a_start, a_end, b_start, b_end) -> bool:
    return a_start <= b_end and b_start <= a_end


def score(report: OpsReport, runtime_s: float = 0.0) -> Scores:
    truth = report.snapshot.truth
    assert truth is not None, "scoring needs a snapshot with ground truth"
    logs = report.clustered_logs

    h, c, v = homogeneity_completeness_v_measure(logs["template_id"], logs["cluster"])
    books = cluster_runbooks(logs)
    predicted_cat = logs["cluster"].map(lambda cid: books[cid].category)
    true_cat = logs["template_id"].map(truth.template_category)
    cat_acc = float((predicted_cat == true_cat).mean())

    # log incidents vs injected incidents that emit a template
    log_truth = [i for i in truth.incidents if i.template]
    matched, template_ok = 0, 0
    used = set()
    for t in log_truth:
        for k, inc in enumerate(report.incidents):
            if k not in used and inc.app == t.app and _overlaps(inc.start, inc.end, t.start, t.end + _hour()):
                used.add(k)
                matched += 1
                majority = logs[logs.cluster == inc.cluster].template_id.mode().iloc[0]
                template_ok += majority == t.template
                break
    true_positive_preds = sum(
        any(inc.app == t.app and _overlaps(inc.start, inc.end, t.start, t.end + _hour()) for t in log_truth)
        for inc in report.incidents
    )

    # health anomaly episodes vs all injected incidents
    delays, hit = [], 0
    for t in truth.incidents:
        eps = [e for e in report.episodes if e.app == t.app and _overlaps(e.start, e.end, t.start, t.end)]
        if eps:
            hit += 1
            delays.append(max(0.0, (min(e.start for e in eps) - t.start).total_seconds() / 3600))
    ep_tp = sum(
        any(e.app == t.app and _overlaps(e.start, e.end, t.start, t.end) for t in truth.incidents)
        for e in report.episodes
    )

    # deploy correlation: linked incidents must point at the right revision, unlinked ones at nothing
    link_ok = []
    for t in truth.incidents:
        eps = [e for e in report.episodes if e.app == t.app and _overlaps(e.start, e.end, t.start, t.end)]
        if eps:
            link_ok.append(eps[0].suspect_deploy == t.linked_deploy)

    drift_ok = [set(r.flags) == set(truth.drift[r.app]) for r in report.drift.itertuples()]

    return Scores(
        homogeneity=h,
        completeness=c,
        v_measure=v,
        category_accuracy=cat_acc,
        templates_found=logs["cluster"].nunique(),
        templates_true=logs["template_id"].nunique(),
        incident_recall=matched / max(len(log_truth), 1),
        incident_precision=true_positive_preds / max(len(report.incidents), 1),
        incident_template_match=template_ok / max(matched, 1),
        anomaly_recall=hit / len(truth.incidents),
        anomaly_precision=ep_tp / max(len(report.episodes), 1),
        detection_delay_h=float(np.mean(delays)) if delays else float("nan"),
        deploy_link_correct=float(np.mean(link_ok)) if link_ok else float("nan"),
        drift_app_accuracy=float(np.mean(drift_ok)),
        runtime_s=runtime_s,
    )


def _hour() -> pd.Timedelta:
    return pd.Timedelta(minutes=59)


def evaluate(seeds: list[int], hard: bool = False) -> list[Scores]:
    results = []
    for seed in seeds:
        t0 = time.perf_counter()
        report = run(MockSource(seed, hard).load())
        results.append(score(report, time.perf_counter() - t0))
    return results


ROWS = [
    ("Log clustering V-measure (vs true templates)", "v_measure", "{:.3f}"),
    ("Log clustering homogeneity / completeness", ("homogeneity", "completeness"), "{:.3f}"),
    ("Runbook category accuracy (per log line)", "category_accuracy", "{:.1%}"),
    ("Templates mined / true templates", ("templates_found", "templates_true"), "{:.1f}"),
    ("Log-burst incident recall", "incident_recall", "{:.1%}"),
    ("Log-burst incident precision", "incident_precision", "{:.1%}"),
    ("Incident -> correct template", "incident_template_match", "{:.1%}"),
    ("Health anomaly recall (7 injected incidents)", "anomaly_recall", "{:.1%}"),
    ("Health anomaly episode precision", "anomaly_precision", "{:.1%}"),
    ("Mean detection delay (hours)", "detection_delay_h", "{:.2f}"),
    ("Deploy -> incident link correct", "deploy_link_correct", "{:.1%}"),
    ("Release drift flags exact match (per app)", "drift_app_accuracy", "{:.1%}"),
    ("Pipeline runtime per tenant (s)", "runtime_s", "{:.2f}"),
]


def to_markdown(easy: list[Scores], hard: list[Scores], label: str = "") -> str:
    def cell(results: list[Scores], keys: tuple[str, ...], fmt: str) -> str:
        return " / ".join(fmt.format(np.nanmean([getattr(r, k) for r in results])) for k in keys)

    seeds = f"{len(easy)} {label + ' ' if label else ''}seeds"
    lines = [f"| Metric (mean over {seeds}) | Easy tenant | Hard tenant |", "|---|---|---|"]
    for label, key, fmt in ROWS:
        keys = key if isinstance(key, tuple) else (key,)
        lines.append(f"| {label} | {cell(easy, keys, fmt)} | {cell(hard, keys, fmt)} |")
    return "\n".join(lines)


TUNING_SEEDS_NOTE = "seeds 1..N were used while tuning thresholds and the ablation"
HOLDOUT_START = 101


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the copilot on synthetic tenants")
    parser.add_argument("--seeds", type=int, default=10, help=f"tuning seeds 1..N ({TUNING_SEEDS_NOTE})")
    parser.add_argument(
        "--holdout",
        type=int,
        default=10,
        help=f"held-out seeds {HOLDOUT_START}..{HOLDOUT_START}+N-1, never used for tuning (0 to skip)",
    )
    args = parser.parse_args()
    seeds = list(range(1, args.seeds + 1))
    print(f"### Tuning seeds 1-{args.seeds}\n")
    print(to_markdown(evaluate(seeds), evaluate(seeds, hard=True), "tuning"))
    if args.holdout > 0:
        held = list(range(HOLDOUT_START, HOLDOUT_START + args.holdout))
        print(f"\n### Held-out seeds {held[0]}-{held[-1]}\n")
        print(to_markdown(evaluate(held), evaluate(held, hard=True), "held-out"))


if __name__ == "__main__":
    main()
