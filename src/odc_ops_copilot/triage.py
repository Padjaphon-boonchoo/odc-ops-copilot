"""Log triage: mask PII and variables, cluster messages into templates, find bursts, attach a runbook."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

WILDCARD = "<*>"
# Order matters: specific shapes first, bare numbers last. This is a best-effort regex list, not a PII scanner:
# free-text names, addresses, phone numbers in unusual formats, etc. are NOT detected.
MASKS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"https?://\S+?(?=[)\s]|$)"), "<URL>"),
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "<GUID>"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "<EMAIL>"),
    (re.compile(r"\b(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?::\d+)?\b"), "<IP>"),
    (
        re.compile(r"(?<![\w:])(?:[0-9a-f]{1,4}:){3,7}[0-9a-f]{1,4}\b|(?<![\w:])[0-9a-f]{0,4}::[0-9a-f:]*\b", re.I),
        "<IP>",
    ),
    # secrets in key=value / key: value / "Bearer x" form: keep the key, drop the value
    (
        re.compile(
            r"\b(token|access_token|api[_-]?key|secret|password|passwd|pwd|bearer)(\s*[=:]\s*|\s+)[^\s,;)]+", re.I
        ),
        r"\1\2<SECRET>",
    ),
    # likely usernames: user=x / username: x / "for user x" / "by first.last"
    (re.compile(r"\b(user(?:name)?|login|uid|account)(\s*[=:]\s*)(?!<)[^\s,;)]+", re.I), r"\1\2<USER>"),
    (re.compile(r"\b((?:for|by) user)\s+(?!<)[^\s,;:)]+", re.I), r"\1 <USER>"),
    (re.compile(r"\bby\s+[a-z][\w-]*\.[a-z][\w.-]*", re.I), "by <USER>"),
    # long opaque IDs / tokens: >= 16 chars mixing letters and digits (session ids, API keys, hashes)
    (re.compile(r"\b(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9_-]{16,}\b"), "<TOKEN>"),
    (re.compile(r"(?<!HTTP )\b\d+(?:\.\d+)?\b"), "<NUM>"),  # keep HTTP status codes: they carry meaning
]


PREFIX = re.compile(r"^(?:\[[^\]]*\]\s*)+")  # leading tags such as "[Retry 2/3]" or "[worker-4]"


def mask(message: str, strip_prefix: bool = True) -> str:
    """Replace URLs, GUIDs, e-mails, IPs, secrets, likely usernames, long tokens and numbers (see MASKS).
    Masked text is also what we would ever send to an LLM.
    Leading bracket tags are dropped: they shift every token and break positional template matching."""
    if strip_prefix:
        message = PREFIX.sub("", message)
    for pattern, token in MASKS:
        message = pattern.sub(token, message)
    return message


@dataclass
class _Cluster:
    tokens: list[str]
    members: list[str] = field(default_factory=list)


class TemplateMiner:
    """Drain-style online template miner: same token count + positional similarity >= threshold merges,
    differing positions become a wildcard."""

    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold
        self.clusters: list[_Cluster] = []

    @staticmethod
    def _similarity(template: list[str], tokens: list[str]) -> float:
        same = sum(a == b for a, b in zip(template, tokens, strict=True) if a != WILDCARD)
        return same / len(tokens)

    def add(self, masked: str) -> int:
        tokens = masked.split()
        best, best_sim = None, 0.0
        for i, c in enumerate(self.clusters):
            if len(c.tokens) != len(tokens) or c.tokens[0] != tokens[0]:
                continue
            sim = self._similarity(c.tokens, tokens)
            if sim > best_sim:
                best, best_sim = i, sim
        if best is not None and best_sim >= self.threshold:
            c = self.clusters[best]
            c.tokens = [a if a == b else WILDCARD for a, b in zip(c.tokens, tokens, strict=True)]
            c.members.append(masked)
            return best
        self.clusters.append(_Cluster(tokens, [masked]))
        return len(self.clusters) - 1

    def template(self, cluster_id: int) -> str:
        return " ".join(self.clusters[cluster_id].tokens)


def cluster_logs(
    logs: pd.DataFrame, threshold: float = 0.6, strip_prefix: bool = True
) -> tuple[pd.DataFrame, TemplateMiner]:
    """Return logs with `masked` and `cluster` columns. Unique masked strings are mined most-frequent first,
    so templates stay stable regardless of log order."""
    out = logs.copy()
    out["masked"] = out["message"].map(lambda m: mask(m, strip_prefix))
    miner = TemplateMiner(threshold)
    mapping = {m: miner.add(m) for m in out["masked"].value_counts().index}
    out["cluster"] = out["masked"].map(mapping)
    return out, miner


# ---------------------------------------------------------------- runbook rules


@dataclass(frozen=True)
class Runbook:
    category: str
    likely_cause: str
    action: str


RULES: list[tuple[re.Pattern[str], Runbook]] = [
    (
        re.compile(r"Timeout calling REST API", re.I),
        Runbook(
            "INTEGRATION_TIMEOUT",
            "A consumed REST API is slow or unreachable.",
            "Check the provider's status and latency; confirm timeout settings; add retry with backoff or a "
            "circuit breaker; inform the API owner.",
        ),
    ),
    (
        re.compile(r"Database command timeout|aggregate", re.I),
        Runbook(
            "DB_TIMEOUT",
            "Slow aggregate or SQL query, often from missing index, large data or lock contention.",
            "Find the slow aggregate in traces; add filters/pagination or an index; check for long-running jobs.",
        ),
    ),
    (
        re.compile(r"Null reference|not set to an instance", re.I),
        Runbook(
            "APP_BUG",
            "Code defect in a server action, frequently introduced by a recent release.",
            "Compare with the previous revision; roll back Production if it started after a deploy; add a null check "
            "and a regression test.",
        ),
    ),
    (
        re.compile(r"execution limit|exceeded the \d+s", re.I),
        Runbook(
            "EXTLIB_TIMEOUT",
            "External library action hit the platform execution time limit.",
            "Profile the action; move heavy work to an async/background job; batch the input.",
        ),
    ),
    (
        re.compile(r"Out of memory", re.I),
        Runbook(
            "EXTLIB_MEMORY",
            "External library exceeded the memory limit.",
            "Stream instead of loading whole files; reduce payload size; split the work.",
        ),
    ),
    (
        re.compile(r"HTTP 50[0-9]|Service Unavailable", re.I),
        Runbook(
            "UPSTREAM_DOWN",
            "A downstream service is returning 5xx.",
            "Check the provider status page; enable graceful degradation; open a ticket with the provider.",
        ),
    ),
    (
        re.compile(r"Login failed|invalid credentials", re.I),
        Runbook(
            "AUTH_FAILURE",
            "Failed sign-ins: user error, or a brute-force/credential-stuffing attempt if bursty.",
            "Check source IP spread; confirm lockout policy; alert security if the rate is abnormal.",
        ),
    ),
    (
        re.compile(r"Unique constraint|duplicate key", re.I),
        Runbook(
            "DATA_INTEGRITY",
            "Duplicate insert, usually a double-submit or a race in an integration.",
            "Make the create idempotent; check for double clicks or retried webhooks.",
        ),
    ),
    (
        re.compile(r"Session expired", re.I),
        Runbook("SESSION", "Normal session expiry.", "No action unless the volume changes sharply."),
    ),
]
UNKNOWN = Runbook("UNKNOWN", "No matching runbook rule.", "Read sample messages and traces; add a rule once known.")


def runbook_for(template: str) -> Runbook:
    for pattern, rb in RULES:
        if pattern.search(template):
            return rb
    return UNKNOWN


def cluster_runbooks(clustered: pd.DataFrame) -> dict[int, Runbook]:
    """Category per cluster by majority vote over its member messages, weighted by frequency.
    Voting on members (not on the wildcarded template) keeps keywords that the template generalised away."""
    result: dict[int, Runbook] = {}
    for cid, g in clustered.groupby("cluster"):
        votes: dict[str, int] = {}
        books: dict[str, Runbook] = {}
        for masked, n in g["masked"].value_counts().items():
            rb = runbook_for(masked)
            votes[rb.category] = votes.get(rb.category, 0) + int(n)
            books[rb.category] = rb
        result[int(cid)] = books[max(votes, key=votes.get)]
    return result


# ---------------------------------------------------------------- incidents from bursts

LEVEL_WEIGHT = {"ERROR": 3, "WARN": 1, "INFO": 0}


@dataclass
class LogIncident:
    app: str
    cluster: int
    template: str
    level: str
    start: pd.Timestamp
    end: pd.Timestamp
    count: int
    peak_per_hour: int
    baseline_per_hour: float
    runbook: Runbook
    samples: list[str]
    priority: str = "P3"
    suspect_deploy: str | None = None

    @property
    def burst_ratio(self) -> float:
        return self.peak_per_hour / max(self.baseline_per_hour, 0.5)


def _priority(level: str, peak: int, ratio: float) -> str:
    if level != "ERROR":
        return "P4" if ratio < 10 else "P3"
    if peak >= 50 and ratio >= 10:
        return "P1"
    if peak >= 20:
        return "P2"
    return "P3"


def detect_log_incidents(
    clustered: pd.DataFrame, miner: TemplateMiner, min_per_hour: int = 8, min_ratio: float = 5.0
) -> list[LogIncident]:
    """A burst is an hour where one template in one app logs >= min_per_hour lines and >= min_ratio x its
    typical hourly rate. Consecutive burst hours (gap <= 1h) form one incident."""
    if clustered.empty:
        return []
    df = clustered.assign(hour=clustered["ts"].dt.floor("h"))
    span_hours = max(1.0, (df.hour.max() - df.hour.min()).total_seconds() / 3600 + 1)
    incidents: list[LogIncident] = []
    books = cluster_runbooks(clustered)
    for (app, cid), g in df.groupby(["app", "cluster"]):
        hourly = g.groupby("hour").size()
        # robust baseline: mean over hours that are not bursts
        quiet = hourly[hourly < min_per_hour]
        baseline = quiet.sum() / span_hours
        burst_hours = hourly[(hourly >= min_per_hour) & (hourly >= min_ratio * max(baseline, 0.5))].index
        if len(burst_hours) == 0:
            continue
        groups: list[list[pd.Timestamp]] = [[burst_hours[0]]]
        for h in burst_hours[1:]:
            if h - groups[-1][-1] <= pd.Timedelta(hours=2):
                groups[-1].append(h)
            else:
                groups.append([h])
        template = miner.template(cid)
        level = max(g.level, key=lambda lv: LEVEL_WEIGHT.get(lv, 0))
        for hours in groups:
            start, end = hours[0], hours[-1]
            in_burst = g[(g.hour >= start) & (g.hour <= end)]
            peak = int(hourly.loc[hours].max())
            inc = LogIncident(
                app=app,
                cluster=int(cid),
                template=template,
                level=level,
                start=start,
                end=end + pd.Timedelta(minutes=59),
                count=len(in_burst),
                peak_per_hour=peak,
                baseline_per_hour=round(baseline, 3),
                runbook=books[int(cid)],
                samples=in_burst["masked"].drop_duplicates().head(3).tolist(),
            )
            inc.priority = _priority(level, peak, inc.burst_ratio)
            incidents.append(inc)
    return sorted(incidents, key=lambda i: (i.priority, -i.count))
