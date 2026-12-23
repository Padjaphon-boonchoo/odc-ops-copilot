"""Incident write-ups and ticket payloads.

Offline mode (default) is deterministic and needs no key. With GEMINI_API_KEY set and the `llm` extra installed,
Gemini rewrites the summary. Only masked templates/samples and aggregate numbers are sent, never raw messages.
Masking is regex-based and best effort (see `triage.MASKS`): it does not catch every kind of personal data.
"""

from __future__ import annotations

import json
import os

from odc_ops_copilot.triage import LogIncident


def offline_summary(inc: LogIncident) -> str:
    window = f"{inc.start:%Y-%m-%d %H:%M}–{inc.end:%H:%M}"
    lines = [
        f"{inc.priority} {inc.runbook.category} in {inc.app}: {inc.count} {inc.level} lines between {window} "
        f"(peak {inc.peak_per_hour}/h, {inc.burst_ratio:.0f}x the normal rate).",
        f"Pattern: {inc.template}",
        f"Likely cause: {inc.runbook.likely_cause}",
    ]
    if inc.suspect_deploy:
        lines.append(f"Started within 3h of Production deploy {inc.suspect_deploy}: treat it as the first suspect.")
    lines.append(f"Suggested action: {inc.runbook.action}")
    return "\n".join(lines)


def llm_prompt(inc: LogIncident) -> str:
    facts = {
        "app": inc.app,
        "priority": inc.priority,
        "category": inc.runbook.category,
        "level": inc.level,
        "template": inc.template,
        "samples": inc.samples,
        "count": inc.count,
        "peak_per_hour": inc.peak_per_hour,
        "normal_per_hour": inc.baseline_per_hour,
        "start": str(inc.start),
        "end": str(inc.end),
        "suspect_deploy": inc.suspect_deploy,
        "runbook_hint": inc.runbook.action,
    }
    return (
        "You are an L2 support engineer for a low-code platform. Write a short incident note for the on-call "
        "channel: one-line impact, most likely cause, and three concrete next steps. Use only these facts; "
        "say so if they are not enough.\n" + json.dumps(facts, ensure_ascii=False)
    )


def summarize(inc: LogIncident, api_key: str | None = None, model: str = "gemini-2.5-flash") -> tuple[str, str]:
    """Return (text, mode). Falls back to offline on any LLM error."""
    api_key = api_key or os.getenv("GEMINI_API_KEY")
    if api_key:
        try:
            from google import genai

            resp = genai.Client(api_key=api_key).models.generate_content(model=model, contents=llm_prompt(inc))
            if resp.text:
                return resp.text.strip(), "gemini"
        except Exception:  # noqa: BLE001 - any failure falls back to the deterministic note
            pass
    return offline_summary(inc), "offline"


PRIORITY_NAME = {"P1": "Highest", "P2": "High", "P3": "Medium", "P4": "Low"}


def ticket_payload(inc: LogIncident, project_key: str = "OPS", summary_text: str | None = None) -> dict:
    """Body for a Jira-style `POST /rest/api/2/issue`. Built only: this project never sends it anywhere."""
    return {
        "fields": {
            "project": {"key": project_key},
            "issuetype": {"name": "Incident"},
            "summary": f"[{inc.priority}] {inc.app}: {inc.runbook.category} burst ({inc.count} lines)",
            "description": summary_text or offline_summary(inc),
            "priority": {"name": PRIORITY_NAME[inc.priority]},
            "labels": ["ops-copilot", inc.runbook.category.lower(), inc.app.lower()],
        }
    }
