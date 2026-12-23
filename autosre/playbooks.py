"""Fixed playbooks: one per known fault.

Each playbook states its preconditions, the files and keys it may change, its
risk level and whether a person must approve it. The planner never invents a
change; it only fills in the values of the matching playbook.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List

from .features import extract


class PlanError(Exception):
    """A precondition failed, so the playbook must not be used."""


@dataclass
class Plan:
    fault: str
    playbook: str
    component: str
    risk: str
    requires_approval: bool
    reversible: bool
    allowed_files: List[str]
    allowed_keys: List[str]
    files: Dict[str, dict]
    actions: List[str]
    preconditions: List[str] = field(default_factory=list)


PLAYBOOKS = {
    "missing_config": {"playbook": "restore-known-good-config", "component": "orders",
                       "risk": "low", "approval": False, "reversible": True},
    "traffic_overload": {"playbook": "scale-gateway-replicas", "component": "gateway",
                         "risk": "low", "approval": False, "reversible": True},
    "disk_full": {"playbook": "database-disk-cleanup", "component": "database",
                  "risk": "medium", "approval": True, "reversible": False},
}

TARGET_UTILISATION = 0.7


def make_plan(fault: str, repo, window: List[dict], incident_id: str) -> Plan:
    if fault not in PLAYBOOKS:
        raise PlanError(f"no playbook for '{fault}'")
    spec = PLAYBOOKS[fault]
    configs = repo.configs_at("main")
    f = extract(window)
    pre: List[str] = []

    if fault == "missing_config":
        rel = "configs/orders.json"
        orders = configs["orders"]
        if orders.get("db_url"):
            raise PlanError("precondition failed: orders config on main already has db_url")
        pre.append("orders config on main has no db_url")
        found = repo.last_value(rel, "db_url")
        if not found:
            raise PlanError("precondition failed: no earlier commit has a db_url to restore")
        sha, value = found
        pre.append(f"known-good value found in commit {sha[:8]}")
        if f["log_config_errors"] == 0:
            raise PlanError("precondition failed: no config errors in the orders logs")
        pre.append(f"{int(f['log_config_errors'])} config error lines in the window")
        new = copy.deepcopy(orders)
        new["db_url"] = value
        return Plan(fault, spec["playbook"], spec["component"], spec["risk"], spec["approval"],
                    spec["reversible"], [rel], ["db_url"], {rel: new},
                    [f"restore orders.db_url = '{value}' from commit {sha[:8]}"], pre)

    if fault == "traffic_overload":
        rel = "configs/gateway.json"
        gw = configs["gateway"]
        cap = float(gw["capacity_per_replica_rps"])
        peak = max(s["metrics"]["gateway"]["rps"] for s in window)
        util = peak / (gw["replicas"] * cap)
        if util < 0.9:
            raise PlanError(f"precondition failed: gateway utilisation {util:.0%} is below 90%")
        pre.append(f"gateway utilisation {util:.0%} (peak {peak:.0f} rps, {gw['replicas']} replicas)")
        if gw["replicas"] >= gw["max_replicas"]:
            raise PlanError("precondition failed: gateway already at its replica limit")
        target = min(gw["max_replicas"], max(gw["replicas"] + 1, math.ceil(peak / (cap * TARGET_UTILISATION))))
        pre.append(f"target {target} replicas is within the limit of {gw['max_replicas']}")
        new = copy.deepcopy(gw)
        new["replicas"] = target
        return Plan(fault, spec["playbook"], spec["component"], spec["risk"], spec["approval"],
                    spec["reversible"], [rel], ["replicas"], {rel: new},
                    [f"scale gateway replicas {gw['replicas']} -> {target} "
                     f"(expected utilisation {peak / (target * cap):.0%})"], pre)

    # disk_full
    disk = f["db_disk_last"]
    if disk < 85:
        raise PlanError(f"precondition failed: database disk at {disk:.0f}% (cleanup needs 85% or more)")
    pre.append(f"database disk at {disk:.1f}%, growing {f['db_disk_slope']:.2f} points per step")
    rel = f"operations/cleanup-{incident_id}.json"
    op = {"action": "database_cleanup", "target": "database", "incident": incident_id,
          "scope": "archived WAL segments and server logs older than 24 hours",
          "also": "restart the stuck log archiver"}
    return Plan(fault, spec["playbook"], spec["component"], spec["risk"], spec["approval"],
                spec["reversible"], [rel], [], {rel: op},
                ["run database cleanup (archived WAL and old logs) and restart the log archiver",
                 "this action cannot be undone by a Git revert"], pre)
