"""Turn an observation window (a list of samples) into a fixed feature vector."""
from __future__ import annotations

import math
import re
from typing import Dict, List

import numpy as np

LOG_PATTERNS = {
    "log_config_errors": re.compile(r"config error|required key|Back-off restarting", re.I),
    "log_timeouts": re.compile(r"timeout|503|queue full|rate limit", re.I),
    "log_disk": re.compile(r"No space left|disk usage at|write to WAL", re.I),
}

FEATURE_NAMES = [
    "gw_error_rate", "gw_latency_log", "gw_cpu", "gw_rps_per_replica",
    "orders_error_rate", "orders_latency_log", "orders_cpu", "orders_restarts",
    "db_disk_last", "db_disk_slope", "db_error_rate", "db_latency_log",
    "log_config_errors", "log_timeouts", "log_disk", "log_error_lines",
]


def extract(window: List[dict]) -> Dict[str, float]:
    m = lambda comp, key: np.array([s["metrics"][comp][key] for s in window], dtype=float)
    disk = m("database", "disk_pct")
    slope = float(np.polyfit(np.arange(len(disk)), disk, 1)[0]) if len(disk) > 1 else 0.0
    logs = [line for s in window for line in s["logs"]]
    f = {
        "gw_error_rate": float(m("gateway", "error_rate").mean()),
        "gw_latency_log": math.log1p(float(m("gateway", "latency_ms").mean())),
        "gw_cpu": float(m("gateway", "cpu_pct").mean()),
        "gw_rps_per_replica": float((m("gateway", "rps") / m("gateway", "replicas")).mean()),
        "orders_error_rate": float(m("orders", "error_rate").mean()),
        "orders_latency_log": math.log1p(float(m("orders", "latency_ms").mean())),
        "orders_cpu": float(m("orders", "cpu_pct").mean()),
        "orders_restarts": float(m("orders", "restarts").sum()),
        "db_disk_last": float(disk[-1]),
        "db_disk_slope": slope,
        "db_error_rate": float(m("database", "error_rate").mean()),
        "db_latency_log": math.log1p(float(m("database", "latency_ms").mean())),
    }
    for name, rx in LOG_PATTERNS.items():
        f[name] = float(sum(1 for line in logs if rx.search(line["message"])))
    f["log_error_lines"] = float(sum(1 for line in logs if line["level"] == "ERROR"))
    return f


def vector(window: List[dict]) -> np.ndarray:
    f = extract(window)
    return np.array([f[k] for k in FEATURE_NAMES], dtype=float)
