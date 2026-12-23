"""Incident reports (Markdown + JSON) and the notification emails."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Tuple

from . import mail
from .config import STEP_SECONDS


def _fmt_steps(n) -> str:
    if n is None:
        return "-"
    secs = n * STEP_SECONDS
    return f"{n} steps (~{secs // 60}m {secs % 60:02d}s)"


def durations(inc, lab) -> dict:
    inj = (lab.state or {}).get("injected")
    out = {"handling_steps": inc.t_end - inc.t_received}
    if inj:
        out["inject_step"] = inj["step"]
        out["detection_steps"] = inc.request.received_step - inj["step"]
        if inc.t_verified is not None:
            out["recovery_steps"] = inc.t_verified - inj["step"]
    return out


def build(inc, lab) -> dict:
    d = durations(inc, lab)
    w = inc.window
    snap = w[-1]["metrics"] if w else {}
    return {
        "incident": inc.request.id,
        "status": inc.status,
        "reason": inc.reason,
        "request": {k: v for k, v in asdict(inc.request).items() if k != "body"},
        "request_body": inc.request.body,
        "observation": {"windows": len(inc.windows), "breached_rules": inc.symptoms, "last_sample": snap},
        "diagnosis": {"ranking": [(l, round(p, 3)) for l, p in inc.ranking],
                      "top_features": [(n, round(v, 3)) for n, v in inc.top_features],
                      "rule_baseline": inc.baseline},
        "plan": asdict(inc.plan) if inc.plan else None,
        "pull_request": asdict(inc.pr) if inc.pr else None,
        "operations": inc.operations,
        "approval": inc.pr.review if inc.pr and inc.pr.review else
                    ("not required" if inc.plan and not inc.plan.requires_approval else None),
        "timing": d,
        "ground_truth_for_evaluation_only": (lab.state or {}).get("injected"),
        "emails": inc.emails,
        "harness_trace": inc.trace,
    }


def markdown(rep: dict) -> str:
    t = rep["timing"]
    r = rep["request"]
    L = [f"# Incident report {rep['incident']}", "",
         f"**Outcome:** {rep['status']} - {rep['reason']}", "",
         "## Request", "",
         f"- Source: {r['source']} from {r['sender']}",
         f"- Subject: {r['subject']}",
         f"- Received at step {r['received_step']}; service hint: {r['service_hint'] or '-'}; "
         f"symptoms in text: {', '.join(r['symptoms']) or '-'}; priority: {r['priority']}", "",
         "## Observation", "",
         f"- Windows collected: {rep['observation']['windows']}",
         f"- Rules breached: {', '.join(rep['observation']['breached_rules']) or 'none'}"]
    s = rep["observation"]["last_sample"]
    if s:
        L += [f"- Last sample: gateway error {s['gateway']['error_rate']:.1%}, p95 {s['gateway']['latency_ms']:.0f} ms, "
              f"CPU {s['gateway']['cpu_pct']:.0f}%; orders error {s['orders']['error_rate']:.1%}, restarts "
              f"{s['orders']['restarts']}; database disk {s['database']['disk_pct']:.1f}%"]
    L += ["", "## Diagnosis", ""]
    if rep["diagnosis"]["ranking"]:
        L += ["| fault | score |", "|---|---|"] + [f"| {l} | {p:.3f} |" for l, p in rep["diagnosis"]["ranking"]]
        L += ["", "Features that raised the top score: " +
              ", ".join(f"{n} (+{v:.2f})" for n, v in rep["diagnosis"]["top_features"]),
              f"", f"Rule baseline (for comparison only): {rep['diagnosis']['rule_baseline']}"]
    else:
        L.append("- not run (no incident confirmed)")
    if rep["plan"]:
        p = rep["plan"]
        L += ["", "## Proposed action", "", f"- Playbook: {p['playbook']} on {p['component']} "
              f"(risk {p['risk']}, approval {'required' if p['requires_approval'] else 'not required'})"]
        L += [f"- {a}" for a in p["actions"]] + [f"- precondition: {c}" for c in p["preconditions"]]
    if rep["pull_request"]:
        pr = rep["pull_request"]
        L += ["", "## Pull request", "", f"- PR #{pr['number']} `{pr['branch']}` -> main, status **{pr['status']}**"]
        L += [f"- [{'x' if c['passed'] else ' '}] {c['name']}: {c['detail']}" for c in pr["checks"]]
        if pr["staging"]:
            L.append(f"- [{'x' if pr['staging']['passed'] else ' '}] staging: {pr['staging']['detail']}")
        if pr["review"]:
            L.append(f"- review: {pr['review']['reviewer']} - {pr['review']['decision']}")
    if rep["operations"]:
        L += ["", "Operations executed: " + "; ".join(rep["operations"])]
    L += ["", "## Timing", "",
          f"- Detection (fault start to request): {_fmt_steps(t.get('detection_steps'))}",
          f"- Agent handling time: {_fmt_steps(t.get('handling_steps'))}",
          f"- Recovery (fault start to verified recovery): {_fmt_steps(t.get('recovery_steps'))}",
          "", "One step is taken as 10 seconds of simulated time (assumption).", "",
          "## Harness trace", "", "| # | step | kind | tool | result |", "|---|---|---|---|---|"]
    for x in rep["harness_trace"]:
        res = x["result"].replace("|", "/")
        flag = "" if x["allowed"] else " (REFUSED)"
        L.append(f"| {x['seq']} | {x['step_start']} | {x['kind']} | {x['tool']}{flag} | {res} |")
    gt = rep["ground_truth_for_evaluation_only"]
    if gt:
        L += ["", f"_Injected fault (hidden from the agent, shown for evaluation): {gt['fault']}, "
                  f"severity {gt['severity']}, step {gt['step']}._"]
    return "\n".join(L) + "\n"


def write_report(inc, lab, harness) -> Path:
    rep = build(inc, lab)
    base = lab.reports / inc.request.id
    base.with_suffix(".json").write_text(json.dumps(rep, indent=2, default=str))
    base.with_suffix(".md").write_text(markdown(rep))
    return base.with_suffix(".md")


def notification_emails(inc) -> List[Tuple[str, str]]:
    r = inc.request
    subject_tag = {"resolved": "RESOLVED", "no_incident": "CLOSED", "handover": "NEEDS ENGINEER",
                   "rolled_back": "ROLLED BACK"}.get(inc.status, inc.status.upper())
    lines = [f"Incident {r.id}: {inc.status}", "", inc.reason, ""]
    if inc.ranking:
        lines.append(f"Diagnosis: {inc.label} (score {inc.confidence:.2f})")
    if inc.plan:
        lines += ["Action: " + "; ".join(inc.plan.actions)]
    if inc.pr:
        lines.append(f"Pull request: #{inc.pr.number} ({inc.pr.status})")
    lines += ["", f"Full report: lab/reports/{r.id}.md", "", "-- AutoSRE agent"]
    body = "\n".join(lines)
    out = [(f"{r.id}-oncall.eml", mail.compose(mail.ONCALL_ADDRESS, f"[{subject_tag}] {r.id} {r.subject}", body))]
    if r.source == "email" and "@" in r.sender:
        reply = ("Hello,\n\nThank you for the report. "
                 + {"resolved": "The problem has been found and fixed. The service is healthy again.",
                    "no_incident": "The monitoring data does not show a problem right now. "
                                   "If it continues, please reply with the time and what you saw.",
                    "handover": "An engineer is now looking at it; the evidence has been collected.",
                    "rolled_back": "A fix was tried but did not hold, so it was undone. "
                                   "An engineer is now looking at it."}.get(inc.status, "")
                 + f"\n\nReference: {r.id}\n\n-- AutoSRE")
        out.append((f"{r.id}-reply.eml", mail.compose(r.sender, f"Re: {r.subject}", reply)))
    return out
