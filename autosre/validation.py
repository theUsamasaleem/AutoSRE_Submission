"""Checks a proposed change must pass before it can reach production.

1. config_schema    every service config on the branch has its required fields
2. replica_limits   replica counts stay between 1 and the configured (and hard) limit
3. change_scope     only files the playbook allows were changed
4. allowed_keys     inside those files, only keys the playbook allows were changed
5. operation_format operation files name a known action and target

The staging test then applies the branch to a copy of production, with the
fault still present, and runs it for a fixed window.
"""
from __future__ import annotations

import json
from typing import List

from . import monitor
from .config import COMPONENTS, HARD_REPLICA_LIMIT, REQUIRED_FIELDS, STAGING_STEPS

KNOWN_OPERATIONS = {"database_cleanup": "database"}


def _check(name: str, passed: bool, detail: str) -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail}


def run_checks(repo, branch: str, plan) -> List[dict]:
    checks = []
    configs = repo.configs_at(branch)
    base = repo.configs_at("main")

    missing = [f"{svc}.{k}" for svc in COMPONENTS for k in REQUIRED_FIELDS[svc]
               if configs.get(svc, {}).get(k) in (None, "")]
    checks.append(_check("config_schema", not missing,
                         "all required fields present" if not missing else f"missing: {', '.join(missing)}"))

    bad = []
    for svc in ("gateway", "orders"):
        cfg = configs.get(svc, {})
        limit = min(int(cfg.get("max_replicas", HARD_REPLICA_LIMIT)), HARD_REPLICA_LIMIT)
        r = cfg.get("replicas")
        if not isinstance(r, int) or not 1 <= r <= limit:
            bad.append(f"{svc}.replicas={r} (allowed 1..{limit})")
        if int(cfg.get("max_replicas", 0)) > HARD_REPLICA_LIMIT:
            bad.append(f"{svc}.max_replicas above hard limit {HARD_REPLICA_LIMIT}")
    checks.append(_check("replica_limits", not bad, "within limits" if not bad else "; ".join(bad)))

    changed = repo.changed_files("main", branch)
    outside = [f for f in changed if f not in plan.allowed_files]
    checks.append(_check("change_scope", changed and not outside,
                         f"changed {changed}" if not outside else f"files outside the playbook: {outside}"))

    key_issues = []
    for rel in changed:
        if rel.startswith("configs/"):
            svc = rel.split("/")[1].replace(".json", "")
            old, new = base.get(svc, {}), configs.get(svc, {})
            diff_keys = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
            extra = [k for k in diff_keys if k not in plan.allowed_keys]
            if extra:
                key_issues.append(f"{rel}: {extra}")
    checks.append(_check("allowed_keys", not key_issues,
                         f"only {plan.allowed_keys or 'no config keys'} changed" if not key_issues
                         else f"keys outside the playbook: {'; '.join(key_issues)}"))

    op_issues = []
    for rel in changed:
        if rel.startswith("operations/"):
            op = json.loads(repo.show(branch, rel) or "{}")
            if KNOWN_OPERATIONS.get(op.get("action")) != op.get("target"):
                op_issues.append(f"{rel}: action={op.get('action')} target={op.get('target')}")
    checks.append(_check("operation_format", not op_issues,
                         "operation files valid" if not op_issues else "; ".join(op_issues)))
    return checks


def staging_test(lab, branch: str) -> dict:
    """Apply the branch to a copy of production (fault still present) and watch it."""
    twin = lab.cluster.copy(reseed=lab.cluster.seed * 31 + lab.cluster.t)
    twin.apply_config(lab.repo.configs_at(branch))
    ops = []
    for op_id, op in sorted(lab.repo.operations_at(branch).items()):
        if op_id not in twin.executed_ops:
            ops.append(twin.run_operation(op_id, op))
    twin.run(STAGING_STEPS)
    ok = monitor.healthy(twin.history, 3)
    s = twin.history[-1]["metrics"]
    detail = (f"after {STAGING_STEPS} steps: gateway error {s['gateway']['error_rate']:.1%}, "
              f"p95 {s['gateway']['latency_ms']:.0f} ms; orders error {s['orders']['error_rate']:.1%}; "
              f"disk {s['database']['disk_pct']:.1f}%")
    if ops:
        detail += f"; operations: {'; '.join(ops)}"
    still = monitor.symptoms(twin.history[-3:])
    if still:
        detail += f"; still breached: {', '.join(still)}"
    return {"passed": ok, "detail": detail}
