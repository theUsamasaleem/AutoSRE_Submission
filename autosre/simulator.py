"""A small simulated service: gateway -> orders -> database.

Each call to `step()` advances the system by one step and records one sample of
metrics per component plus the log lines written during that step. The
behaviour of the services is driven by the configuration that is currently
applied, so a fix only works if it actually changes the configuration (or, for
the disk, runs the cleanup operation).

Faults:
  missing_config   (orders)   a deploy removed `db_url`; pods crash and restart
  traffic_overload (gateway)  traffic rises far above gateway capacity
  disk_full        (database) a stuck log archiver fills the data disk
  memory_leak      (orders)   NOT a trained class; used to test the handover path
"""
from __future__ import annotations

import copy
import json
import math
from typing import Dict, List, Optional

import numpy as np

from .config import GOOD_CONFIG

KEEP_HISTORY = 400


def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(min(hi, max(lo, x)))


class Cluster:
    def __init__(self, seed: int = 0, noise: float = 1.0, log_loss: float = 0.0,
                 config: Optional[dict] = None) -> None:
        self.seed = seed
        self.noise = noise
        self.log_loss = log_loss
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.config = copy.deepcopy(config or GOOD_CONFIG)
        self.fault: Optional[dict] = None
        self.disk_pct = float(self.rng.uniform(55, 70))
        self.base_rps = float(self.rng.uniform(80, 105))
        self.surge = 1.0              # extra production-only traffic (controlled cases)
        self.executed_ops: List[str] = []
        self.history: List[dict] = []

    # ------------------------------------------------------------------ faults
    def inject(self, fault: str, severity: float) -> None:
        self.fault = {"type": fault, "severity": float(severity), "start": self.t, "cleared": False}
        if fault == "missing_config":
            self.config["orders"].pop("db_url", None)

    def active_fault(self) -> Optional[str]:
        if not self.fault or self.fault.get("cleared"):
            return None
        return self.fault["type"]

    # ------------------------------------------------------------ operations
    def apply_config(self, configs: Dict[str, dict]) -> None:
        self.config = copy.deepcopy(configs)

    def run_operation(self, op_id: str, op: dict) -> str:
        if op_id in self.executed_ops:
            return "already executed"
        self.executed_ops.append(op_id)
        if op.get("action") == "database_cleanup":
            freed = self.disk_pct - float(self.rng.uniform(48, 55))
            self.disk_pct -= max(0.0, freed)
            if self.active_fault() == "disk_full":
                self.fault["cleared"] = True      # the stuck archiver is restarted as part of cleanup
            return f"cleanup freed {max(0.0, freed):.1f}% of the disk"
        return "unknown operation ignored"

    # ------------------------------------------------------------------ step
    def step(self) -> dict:
        r, nz, t = self.rng, self.noise, self.t
        ftype = self.active_fault()
        f = self.fault or {}

        # traffic at the gateway
        rps = self.base_rps * (1 + 0.08 * math.sin(t / 25.0)) * (1 + r.normal(0, 0.03 * nz))
        if r.random() < 0.02:
            rps *= 1.25                                    # short harmless burst
        if ftype == "traffic_overload":
            ramp = min(1.0, (t - f["start"] + 1) / 3.0)
            rps *= 1 + (f["severity"] - 1) * ramp
        rps *= self.surge
        gw = self.config["gateway"]
        capacity = max(1, int(gw.get("replicas", 1))) * float(gw.get("capacity_per_replica_rps", 90))
        u = rps / capacity
        gw_err = (u - 1) / u if u > 1 else 0.0
        gw_err = min(1.0, gw_err + abs(r.normal(0.002, 0.0015 * nz)))
        gw_lat = 60.0 / (1 - min(u, 0.93)) * (1 + r.normal(0, 0.05 * nz))
        gw_cpu = _clip(15 + 65 * min(u, 1.3) + r.normal(0, 2.5 * nz))

        # orders service
        orders_cfg = self.config["orders"]
        orders_rps = rps * (1 - gw_err)
        crash = 0.0
        if not orders_cfg.get("db_url"):
            crash = f.get("severity", 1.0) if ftype == "missing_config" else 1.0
        restarts = int(r.poisson(3 * crash)) if crash else 0

        # database disk
        if ftype == "disk_full":
            self.disk_pct += f["severity"] * (1 + r.normal(0, 0.1 * nz))
        else:
            self.disk_pct += r.normal(0.005, 0.01 * nz)
        self.disk_pct = _clip(self.disk_pct)
        write_fail = min(0.9, 0.3 + (self.disk_pct - 97) * 0.2) if self.disk_pct >= 97 else 0.0
        db_err = min(1.0, write_fail * 0.6 + abs(r.normal(0.001, 0.001 * nz)))
        db_lat = 4 * (1 + r.normal(0, 0.1 * nz)) + (40 if write_fail else 0)
        db_cpu = _clip(30 + 10 * orders_rps / 100 + r.normal(0, 3 * nz))

        orders_err = crash * 0.9 + db_err * 0.8 + abs(r.normal(0.003, 0.002 * nz))
        orders_lat = (45 + 2 * db_lat) * (1 + r.normal(0, 0.06 * nz)) + 300 * crash
        orders_cpu = _clip((25 + 15 * orders_rps / 100) * (1 - 0.6 * crash) + r.normal(0, 2.5 * nz))
        if ftype == "memory_leak":
            age = t - f["start"]
            orders_lat += 6 * age * f["severity"]
            orders_err += min(0.35, 0.006 * age * f["severity"])
            orders_cpu = _clip(orders_cpu + 25)
        orders_err = min(1.0, orders_err)

        # logs
        logs: List[dict] = []

        def add(comp: str, level: str, msg: str) -> None:
            if self.log_loss and r.random() < self.log_loss:
                return
            logs.append({"t": t, "component": comp, "level": level, "message": msg})

        for _ in range(int(r.poisson(2))):
            add("gateway", "INFO", f"GET /api/orders 200 {int(gw_lat)}ms")
        if r.random() < 0.05:
            add("database", "WARN", f"slow query took {int(r.uniform(100, 300))}ms")
        if r.random() < 0.03 * nz:
            add("gateway", "WARN", "upstream request timeout (orders) after 2000ms")
        if r.random() < 0.02 * nz:
            add("orders", "WARN", "connection reset by peer")
        if gw_err > 0.05:
            for _ in range(int(r.poisson(min(8.0, 20 * gw_err)))):
                add("gateway", "ERROR", str(r.choice([
                    "503 Service Unavailable: request queue full",
                    "upstream request timeout (orders) after 2000ms",
                    "rate limit exceeded for client pool"])))
        for _ in range(restarts):
            add("orders", "ERROR", "config error: required key 'db_url' is not set")
            add("orders", "WARN", "Back-off restarting failed container orders")
        if self.disk_pct > 85 and r.random() < 0.5:
            add("database", "WARN", f"disk usage at {self.disk_pct:.0f}% on /var/lib/postgresql")
        if write_fail:
            for _ in range(int(r.poisson(4))):
                add("database", "ERROR", str(r.choice([
                    "could not extend file: No space left on device",
                    "could not write to WAL: No space left on device"])))
            add("orders", "ERROR", "insert failed: database write error")
        if ftype == "memory_leak" and r.random() < 0.4:
            add("orders", "ERROR", str(r.choice([
                "java.lang.OutOfMemoryError: Java heap space",
                "GC overhead limit exceeded"])))

        sample = {
            "t": t,
            "metrics": {
                "gateway": {"rps": round(rps, 2), "error_rate": round(gw_err, 4),
                            "latency_ms": round(gw_lat, 1), "cpu_pct": round(gw_cpu, 1),
                            "replicas": int(gw.get("replicas", 1))},
                "orders": {"rps": round(orders_rps, 2), "error_rate": round(orders_err, 4),
                           "latency_ms": round(orders_lat, 1), "cpu_pct": round(orders_cpu, 1),
                           "restarts": restarts, "replicas": int(orders_cfg.get("replicas", 1))},
                "database": {"error_rate": round(db_err, 4), "latency_ms": round(db_lat, 1),
                             "cpu_pct": round(db_cpu, 1), "disk_pct": round(self.disk_pct, 2)},
            },
            "logs": logs,
        }
        self.history.append(sample)
        if len(self.history) > KEEP_HISTORY:
            self.history = self.history[-KEEP_HISTORY:]
        self.t += 1
        return sample

    def run(self, n: int) -> List[dict]:
        return [self.step() for _ in range(n)]

    def window(self, n: int) -> List[dict]:
        return self.history[-n:]

    # ----------------------------------------------------------- persistence
    def copy(self, reseed: Optional[int] = None) -> "Cluster":
        twin = copy.deepcopy(self)
        if reseed is not None:
            twin.rng = np.random.default_rng(reseed)
        return twin

    def to_dict(self) -> dict:
        return {"seed": self.seed, "noise": self.noise, "log_loss": self.log_loss, "t": self.t,
                "config": self.config, "fault": self.fault, "disk_pct": self.disk_pct,
                "base_rps": self.base_rps, "surge": self.surge, "executed_ops": self.executed_ops,
                "history": self.history[-60:], "rng": self.rng.bit_generator.state}

    @classmethod
    def from_dict(cls, d: dict) -> "Cluster":
        c = cls(seed=d["seed"], noise=d["noise"], log_loss=d.get("log_loss", 0.0), config=d["config"])
        for k in ("t", "fault", "disk_pct", "base_rps", "surge", "executed_ops", "history"):
            setattr(c, k, d[k])
        c.rng.bit_generator.state = d["rng"]
        return c

    def save(self, path) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh)

    @classmethod
    def load(cls, path) -> "Cluster":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))
