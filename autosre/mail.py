"""Email intake and outgoing mail.

Two kinds of email start an investigation:
  * alert emails written by the monitoring rule (sender alerts@..., subject "[ALERT] ...")
  * emails written by people, e.g. a support ticket forwarded to the on-call inbox

The email only *starts* the work. It is read with simple keyword rules to get
a service hint, the symptoms and a priority. The diagnosis itself always comes
from the telemetry and the classifier, never from the email text, so a wrong
or exaggerated email cannot push the agent into the wrong fix.

Outgoing mail (alert notices, replies, resolution notices) is written as .eml
files to lab/mail/outbox so it can be opened in any mail client.
"""
from __future__ import annotations

import email
import re
from dataclasses import dataclass, field
from email.message import EmailMessage
from email.policy import default as default_policy
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import List, Optional

AGENT_ADDRESS = "autosre@lab.local"
ONCALL_ADDRESS = "oncall@lab.local"
ALERT_ADDRESS = "alerts@lab.local"

SERVICE_WORDS = {
    "orders": ["order", "checkout", "cart", "purchase", "payment page"],
    "gateway": ["gateway", "website", "site", "api", "homepage", "loading", "page"],
    "database": ["database", "db", "disk", "storage", "postgres", "space"],
}
SYMPTOM_WORDS = {
    "errors": ["error", "500", "503", "fail", "broken", "not working", "exception"],
    "slow": ["slow", "timeout", "timing out", "latency", "hang", "takes forever"],
    "down": ["down", "outage", "unavailable", "cannot access", "can't access"],
    "disk": ["disk", "no space", "storage full", "space left"],
}
URGENT_WORDS = ["urgent", "urgently", "asap", "critical", "outage", "down", "immediately", "p1"]


@dataclass
class IncidentRequest:
    id: str
    source: str                      # "alert" | "email"
    sender: str
    subject: str
    body: str
    received_step: int
    service_hint: Optional[str] = None
    symptoms: List[str] = field(default_factory=list)
    priority: str = "normal"
    alert_rule: Optional[str] = None
    file: Optional[str] = None

    def summary(self) -> str:
        hint = self.service_hint or "unknown service"
        sym = ", ".join(self.symptoms) or "no clear symptom"
        return f"{self.id} [{self.source}, {self.priority}] '{self.subject}' -> {hint}; {sym}"


def parse_email(text: str) -> dict:
    """Accept a full RFC 822 message or plain pasted text."""
    text = text.replace("\r\n", "\n").strip("\n")
    first = text.split("\n", 1)[0]
    if re.match(r"^(From|To|Subject|Date|Return-Path|Received|Message-ID):", first, re.I):
        msg = email.message_from_string(text, policy=default_policy)
        if msg.is_multipart():
            part = msg.get_body(preferencelist=("plain",))
            body = part.get_content() if part else ""
        else:
            body = msg.get_content()
        return {"sender": str(msg.get("From", "unknown")), "to": str(msg.get("To", "")),
                "subject": str(msg.get("Subject", "(no subject)")), "date": str(msg.get("Date", "")),
                "body": body.strip()}
    lines = [l for l in text.split("\n")]
    subject = next((l.strip() for l in lines if l.strip()), "(no subject)")
    return {"sender": "unknown", "to": "", "subject": subject[:120], "date": "", "body": text.strip()}


def _find(words, text) -> bool:
    return any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in words)


def to_request(parsed: dict, inc_id: str, step: int, file: Optional[str] = None) -> IncidentRequest:
    text = f"{parsed['subject']}\n{parsed['body']}".lower()
    is_alert = ALERT_ADDRESS in parsed["sender"].lower() or parsed["subject"].upper().startswith("[ALERT]")
    rule = None
    m = re.search(r"alertname:\s*(\w+)", parsed["body"], re.I)
    if m:
        rule = m.group(1)
    scores = {svc: sum(1 for w in words if _find([w], text)) for svc, words in SERVICE_WORDS.items()}
    m = re.search(r"component:\s*(\w+)", parsed["body"], re.I)
    service = m.group(1).lower() if m else (max(scores, key=scores.get) if max(scores.values()) else None)
    if is_alert and rule:
        # alert bodies contain a full metric snapshot, so read the symptom from the rule name only
        symptoms = [s for key, s in (("ErrorRate", "errors"), ("Latency", "slow"), ("Disk", "disk"))
                    if key.lower() in rule.lower()]
    else:
        symptoms = [s for s, words in SYMPTOM_WORDS.items() if _find(words, text)]
    priority = "high" if is_alert or _find(URGENT_WORDS, text) else "normal"
    return IncidentRequest(id=inc_id, source="alert" if is_alert else "email", sender=parsed["sender"],
                           subject=parsed["subject"], body=parsed["body"], received_step=step,
                           service_hint=service, symptoms=symptoms, priority=priority,
                           alert_rule=rule, file=file)


def compose(to: str, subject: str, body: str, sender: str = AGENT_ADDRESS,
            in_reply_to: Optional[str] = None) -> str:
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = sender, to, subject
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="lab.local")
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    msg.set_content(body, cte="8bit")
    return msg.as_string()


def alert_email(alert, cluster) -> str:
    s = cluster.history[-1]["metrics"]
    body = (f"The monitoring rule below has been firing for 2 consecutive samples.\n\n"
            f"alertname: {alert.rule}\ncomponent: {alert.component}\nmetric: {alert.metric}\n"
            f"value: {alert.value:g}\nthreshold: {alert.threshold:g}\nsimulation step: {alert.t}\n\n"
            f"Current snapshot:\n"
            f"  gateway  error {s['gateway']['error_rate']:.1%}  p95 {s['gateway']['latency_ms']:.0f} ms\n"
            f"  orders   error {s['orders']['error_rate']:.1%}  restarts {s['orders']['restarts']}\n"
            f"  database disk {s['database']['disk_pct']:.1f}%\n")
    return compose(ONCALL_ADDRESS, f"[ALERT] {alert.rule} on {alert.component}", body, sender=ALERT_ADDRESS)


def save(folder: Path, name: str, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_text(text)
    return p
