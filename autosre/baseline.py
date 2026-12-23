"""Rule-based diagnosis used as a baseline for the classifier.

It reads the same window and applies fixed rules in a fixed order, the way an
on-call runbook might: check the disk, then the config errors, then the gateway.
"""
from __future__ import annotations

from typing import List

from .features import extract


def diagnose(window: List[dict]) -> str:
    f = extract(window)
    if f["db_disk_last"] > 90:
        return "disk_full"
    if f["orders_error_rate"] > 0.05 and f["log_config_errors"] > 0:
        return "missing_config"
    if f["gw_error_rate"] > 0.05 or f["gw_latency_log"] > 6.4:   # about 600 ms
        return "traffic_overload"
    return "healthy"
