"""The lab: simulated production + its config repository + PR records + mailboxes.

Everything lives under one folder (default: deliverables/lab) so the state can
be inspected between commands:

  lab/production.json       simulated production system (saved between commands)
  lab/state.json            incident counter and details of the injected fault
  lab/config-repo/          Git repository with the service configuration
  lab/pull_requests/        local pull request records (.json and .md)
  lab/mail/inbox|outbox/    emails received and sent (.eml)
  lab/reports/              incident reports and harness traces
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from .config import GOOD_CONFIG, LAB_DIR, SEVERITY
from .gitrepo import TEAM, ConfigRepo, PRStore
from .simulator import Cluster


class Lab:
    def __init__(self, root: Path, cluster: Cluster, state: dict) -> None:
        self.root = Path(root)
        self.cluster = cluster
        self.state = state
        self.repo = ConfigRepo(self.root / "config-repo")
        self.prs = PRStore(self.root / "pull_requests")
        self.inbox = self.root / "mail" / "inbox"
        self.outbox = self.root / "mail" / "outbox"
        self.reports = self.root / "reports"
        for d in (self.inbox, self.outbox, self.reports):
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(cls, root: Path = LAB_DIR, seed: int = 1, noise: float = 1.0, warmup: int = 20) -> "Lab":
        root = Path(root)
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        cluster = Cluster(seed=seed, noise=noise)
        ConfigRepo.init(root / "config-repo", GOOD_CONFIG)
        lab = cls(root, cluster, {"next_incident": 1, "injected": None, "seed": seed})
        cluster.run(warmup)
        lab.save()
        return lab

    @classmethod
    def open(cls, root: Path = LAB_DIR) -> "Lab":
        root = Path(root)
        if not (root / "production.json").exists():
            raise FileNotFoundError(f"no lab at {root}; run `python -m autosre reset` first")
        cluster = Cluster.load(root / "production.json")
        state = json.loads((root / "state.json").read_text())
        return cls(root, cluster, state)

    def save(self) -> None:
        self.cluster.save(self.root / "production.json")
        (self.root / "state.json").write_text(json.dumps(self.state, indent=2))

    def next_incident_id(self) -> str:
        n = self.state["next_incident"]
        self.state["next_incident"] = n + 1
        return f"INC-{n:04d}"

    # ------------------------------------------------------------- faults
    def inject(self, fault: str, severity: Optional[float] = None) -> float:
        if severity is None:
            lo, hi = SEVERITY[fault]
            severity = float(np.random.default_rng(self.cluster.seed + 99).uniform(lo, hi))
        if fault == "missing_config":
            # the fault arrives the way it does in real life: a bad deploy merged to main
            self.repo.checkout("main")
            bad = copy.deepcopy(self.repo.configs_at("main")["orders"])
            bad.pop("db_url", None)
            bad["version"] = "1.5.0"
            self.repo.write_configs({"orders": bad})
            self.repo.commit("Deploy orders 1.5.0: move settings to new config loader", author=TEAM)
            self.sync()
        self.cluster.inject(fault, severity)
        self.state["injected"] = {"fault": fault, "severity": round(severity, 3), "step": self.cluster.t}
        return severity

    # --------------------------------------------------------- GitOps sync
    def sync(self) -> list:
        """Apply whatever is on main to production (configs, then new operations)."""
        self.cluster.apply_config(self.repo.configs_at("main"))
        done = []
        for op_id, op in sorted(self.repo.operations_at("main").items()):
            if op_id not in self.cluster.executed_ops:
                done.append(f"{op_id}: {self.cluster.run_operation(op_id, op)}")
        return done
