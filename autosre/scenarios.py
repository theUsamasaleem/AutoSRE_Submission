"""Test scenarios: which fault to inject, which email to send, what should happen.

    python -m autosre scenarios          run every scenario and print a table

Each scenario runs in its own temporary lab, so the lab used by the web page
or the other commands is not touched. The same list is shown on the web page
so each combination can also be tried by hand.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from .config import SAMPLES_DIR

# (number, fault to inject or None, email file, approval decision, expected status, what it shows)
SCENARIOS = [
    (1, "missing_config", "checkout_failing.eml", "approve", "resolved",
     "Normal support email. Agent restores db_url from Git history."),
    (2, "missing_config", "payment_500.eml", "approve", "resolved",
     "Different wording (payment page, 500). Same diagnosis."),
    (3, "missing_config", "roman_urdu_checkout.txt", "approve", "resolved",
     "Roman Urdu one-liner, no headers. Keywords 'checkout' and 'error' still found."),
    (4, "missing_config", "plain_paste.txt", "approve", "resolved",
     "A single pasted sentence is enough to start the agent."),
    (5, "missing_config", "misleading_says_slow.eml", "approve", "resolved",
     "Email says 'slow, add servers' but telemetry shows a config error. Agent does NOT scale, it restores config."),
    (6, "traffic_overload", "site_slow.eml", "approve", "resolved",
     "Campaign traffic. Agent scales gateway 2 -> 6 replicas, auto-merged (low risk)."),
    (7, "traffic_overload", "flash_sale_timeouts.eml", "approve", "resolved",
     "Flash sale, timeouts, marked critical -> high priority."),
    (8, "traffic_overload", "misleading_blames_database.eml", "approve", "resolved",
     "Email blames the database. Telemetry says overload. Agent scales the gateway, does not touch the disk."),
    (9, "traffic_overload", "vague_something_wrong.txt", "approve", "resolved",
     "Vague email with no service or symptom. Diagnosis still comes from telemetry."),
    (10, "disk_full", "disk_warning.eml", "approve", "resolved",
     "Risky cleanup. Agent asks for approval, engineer approves, disk freed."),
    (11, "disk_full", "orders_not_saving.eml", "approve", "resolved",
     "Different wording (orders not saving, no space)."),
    (12, "disk_full", "disk_warning.eml", "reject", "handover",
     "Engineer rejects the cleanup. PR closed, nothing changed, handed to a person."),
    (13, None, "false_report.eml", "approve", "no_incident",
     "Nothing is broken. No rule breached, no change, polite reply."),
    (14, None, "angry_customer_exaggerated.eml", "approve", "no_incident",
     "Angry 'SITE IS DOWN!!!' email, but the system is healthy. Email alone cannot cause a change."),
    (15, None, "not_an_incident_request.eml", "approve", "no_incident",
     "Not an incident (logo change request). Closed without any change."),
    (16, None, "misleading_blames_database.eml", "approve", "no_incident",
     "Same 'database' email as #8, but healthy system -> no action."),
]


def describe() -> str:
    rows = ["  #  inject            email                             approval  expected"]
    for n, fault, mail_file, dec, exp, _ in SCENARIOS:
        rows.append(f" {n:2d}  {fault or '(nothing)':<17} {mail_file:<33} {dec:<8}  {exp}")
    return "\n".join(rows)


def run_one(fault, mail_file, decision, model, seed: int = 1) -> dict:
    from . import mail, monitor
    from .agent import Agent
    from .lab import Lab
    from .web import FormReviewer
    lab = Lab.create(Path(tempfile.mkdtemp()) / "lab", seed=seed)
    if fault:
        lab.inject(fault)
        monitor.watch(lab.cluster, 150)           # wait until symptoms are visible
    text = (SAMPLES_DIR / "emails" / mail_file).read_text()
    req = mail.to_request(mail.parse_email(text), lab.next_incident_id(), lab.cluster.t, file=mail_file)
    agent = Agent(lab, model, reviewer=FormReviewer(decision != "reject"), echo=False, write_files=False)
    inc = agent.handle(req)
    return {"status": inc.status, "reason": inc.reason,
            "service_hint": req.service_hint, "priority": req.priority,
            "diagnosis": inc.ranking[0][0] if inc.ranking else None,
            "playbook": inc.plan.playbook if inc.plan else None}


def run_all(model, printer=print) -> int:
    printer("  #  inject            email                             expected     got          ok")
    printer(" " + "-" * 92)
    passed = 0
    for n, fault, mail_file, dec, exp, note in SCENARIOS:
        r = run_one(fault, mail_file, dec, model)
        ok = r["status"] == exp
        passed += ok
        printer(f" {n:2d}  {fault or '(nothing)':<17} {mail_file:<33} {exp:<12} {r['status']:<12} "
                f"{'PASS' if ok else 'FAIL'}")
        printer(f"      email read as: service={r['service_hint']}, priority={r['priority']}"
                + (f" | fix: {r['playbook']}" if r["playbook"] else ""))
        printer(f"      {note}")
    printer(" " + "-" * 92)
    printer(f" {passed}/{len(SCENARIOS)} scenarios behaved as expected")
    return passed
