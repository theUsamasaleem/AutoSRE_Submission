"""Monitoring rules (the alert trigger) and the health check used for verification.

A rule fires when its metric is past the threshold for SUSTAIN consecutive
samples, the same idea as a Prometheus rule with a `for:` clause.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

RULES = [
    # name,                      component,  metric,       threshold
    ("GatewayHighErrorRate",     "gateway",  "error_rate", 0.05),
    ("GatewayHighLatency",       "gateway",  "latency_ms", 600.0),
    ("OrdersHighErrorRate",      "orders",   "error_rate", 0.05),
    ("DatabaseDiskAlmostFull",   "database", "disk_pct",   90.0),
]
SUSTAIN = 2


@dataclass
class Alert:
    rule: str
    component: str
    metric: str
    value: float
    threshold: float
    t: int

    def text(self) -> str:
        return (f"{self.rule}: {self.component} {self.metric} = {self.value:g} "
                f"(threshold {self.threshold:g}) at step {self.t}")


def breaches(sample: dict) -> List[tuple]:
    out = []
    for name, comp, metric, thr in RULES:
        v = sample["metrics"][comp].get(metric)
        if v is not None and v > thr:
            out.append((name, comp, metric, v, thr))
    return out


def firing(history: List[dict]) -> List[Alert]:
    """Rules breached in each of the last SUSTAIN samples."""
    if len(history) < SUSTAIN:
        return []
    last = history[-SUSTAIN:]
    names = set(b[0] for b in breaches(last[0]))
    for s in last[1:]:
        names &= set(b[0] for b in breaches(s))
    alerts = []
    for b in breaches(last[-1]):
        if b[0] in names:
            alerts.append(Alert(b[0], b[1], b[2], b[3], b[4], last[-1]["t"]))
    return alerts


def healthy(history: List[dict], n: int = 3) -> bool:
    """True when no rule is breached in any of the last n samples."""
    return len(history) >= n and not any(breaches(s) for s in history[-n:])


def symptoms(window: List[dict]) -> List[str]:
    """Rules breached in at least two samples of a window (used to confirm a request)."""
    counts = {}
    for s in window:
        for b in breaches(s):
            counts[b[0]] = counts.get(b[0], 0) + 1
    return sorted(k for k, v in counts.items() if v >= 2)


def watch(cluster, max_steps: int) -> Optional[Alert]:
    """Advance the cluster until a rule fires, or give up after max_steps."""
    for _ in range(max_steps):
        cluster.step()
        alerts = firing(cluster.history)
        if alerts:
            return alerts[0]
    return None
