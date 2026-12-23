"""Local Git repository holding the service configuration, and local pull request records.

Layout of the repository:
  configs/gateway.json, configs/orders.json, configs/database.json
  operations/<id>.json      one-off operational requests (e.g. disk cleanup)

`main` is the source of truth: whatever is on `main` is what the GitOps sync
applies to the simulated production system.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .config import COMPONENTS

AGENT = ("autosre-agent", "autosre@lab.local")
TEAM = ("dev-team", "dev-team@lab.local")


class GitError(RuntimeError):
    pass


def _dump(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


class ConfigRepo:
    def __init__(self, path) -> None:
        self.path = Path(path)

    def git(self, *args: str, author=AGENT, check: bool = True) -> str:
        env = dict(os.environ, GIT_AUTHOR_NAME=author[0], GIT_AUTHOR_EMAIL=author[1],
                   GIT_COMMITTER_NAME=author[0], GIT_COMMITTER_EMAIL=author[1])
        p = subprocess.run(["git", "-C", str(self.path), *args], capture_output=True, text=True, env=env)
        if check and p.returncode != 0:
            raise GitError(f"git {' '.join(args)} failed: {p.stderr.strip() or p.stdout.strip()}")
        return p.stdout.strip()

    @classmethod
    def init(cls, path, configs: Dict[str, dict]) -> "ConfigRepo":
        repo = cls(path)
        repo.path.mkdir(parents=True, exist_ok=True)
        repo.git("init", "-q")
        repo.git("checkout", "-q", "-b", "main")
        repo.write_configs(configs)
        (repo.path / "operations").mkdir(exist_ok=True)
        (repo.path / "operations" / ".keep").write_text("")
        repo.commit("Initial known-good configuration", author=TEAM)
        return repo

    # ---------------------------------------------------------------- files
    def write_configs(self, configs: Dict[str, dict]) -> None:
        (self.path / "configs").mkdir(exist_ok=True)
        for svc, cfg in configs.items():
            (self.path / "configs" / f"{svc}.json").write_text(_dump(cfg))

    def write_file(self, rel: str, obj) -> None:
        p = self.path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_dump(obj))

    def show(self, ref: str, rel: str) -> Optional[str]:
        out = subprocess.run(["git", "-C", str(self.path), "show", f"{ref}:{rel}"],
                             capture_output=True, text=True)
        return out.stdout if out.returncode == 0 else None

    def configs_at(self, ref: str = "main") -> Dict[str, dict]:
        out = {}
        for svc in COMPONENTS:
            text = self.show(ref, f"configs/{svc}.json")
            out[svc] = json.loads(text) if text else {}
        return out

    def operations_at(self, ref: str = "main") -> Dict[str, dict]:
        names = self.git("ls-tree", "--name-only", ref, "operations/").splitlines()
        ops = {}
        for rel in names:
            if rel.endswith(".json"):
                ops[Path(rel).stem] = json.loads(self.show(ref, rel))
        return ops

    # ------------------------------------------------------------- commits
    def commit(self, message: str, author=AGENT) -> str:
        self.git("add", "-A", author=author)
        self.git("commit", "-q", "-m", message, author=author)
        return self.head()

    def head(self, ref: str = "HEAD") -> str:
        return self.git("rev-parse", ref)

    def checkout(self, ref: str, create: bool = False) -> None:
        if create:
            self.git("checkout", "-q", "-b", ref)
        else:
            self.git("checkout", "-q", ref)

    def changed_files(self, base: str, head: str) -> List[str]:
        return [f for f in self.git("diff", "--name-only", f"{base}...{head}").splitlines() if f]

    def diff(self, base: str, head: str) -> str:
        return self.git("diff", f"{base}...{head}")

    def merge(self, branch: str, message: str, author=AGENT) -> str:
        self.checkout("main")
        self.git("merge", "--no-ff", "-q", "-m", message, branch, author=author)
        return self.head()

    def revert_merge(self, sha: str, message: str) -> str:
        self.checkout("main")
        self.git("revert", "--no-edit", "-m", "1", sha)
        self.git("commit", "--amend", "-q", "-m", message)
        return self.head()

    def last_value(self, rel: str, key: str) -> Optional[tuple]:
        """Most recent commit on main where `rel` had a non-empty `key`. Returns (sha, value)."""
        for sha in self.git("log", "--format=%H", "main", "--", rel).splitlines():
            text = self.show(sha, rel)
            if text:
                val = json.loads(text).get(key)
                if val:
                    return sha, val
        return None

    def log(self, n: int = 12) -> str:
        return self.git("log", "--oneline", "--graph", f"-{n}", "--all")


# ---------------------------------------------------------------- pull requests
@dataclass
class PullRequest:
    number: int
    incident: str
    title: str
    branch: str
    base: str = "main"
    status: str = "open"           # open | merged | closed | reverted
    risk: str = "low"
    requires_approval: bool = False
    diagnosis: dict = field(default_factory=dict)
    evidence: List[str] = field(default_factory=list)
    proposed_action: List[str] = field(default_factory=list)
    changed_files: List[str] = field(default_factory=list)
    diff: str = ""
    checks: List[dict] = field(default_factory=list)
    staging: dict = field(default_factory=dict)
    review: dict = field(default_factory=dict)
    merge_sha: str = ""
    revert_sha: str = ""
    timeline: List[str] = field(default_factory=list)

    def markdown(self) -> str:
        lines = [f"# PR #{self.number}: {self.title}", "",
                 f"- Incident: {self.incident}", f"- Branch: `{self.branch}` -> `{self.base}`",
                 f"- Status: **{self.status}**",
                 f"- Risk: {self.risk} (approval required: {'yes' if self.requires_approval else 'no'})",
                 "", "## Diagnosis", ""]
        lines += [f"- {k}: {v}" for k, v in self.diagnosis.items()]
        lines += ["", "## Evidence", ""] + [f"- {e}" for e in self.evidence]
        lines += ["", "## Proposed action", ""] + [f"- {a}" for a in self.proposed_action]
        lines += ["", "## Checks", ""]
        lines += [f"- [{'x' if c['passed'] else ' '}] {c['name']}: {c['detail']}" for c in self.checks]
        if self.staging:
            lines += ["", "## Staging", "", f"- passed: {self.staging.get('passed')}",
                      f"- detail: {self.staging.get('detail')}"]
        if self.review:
            lines += ["", "## Review", "", f"- {self.review.get('reviewer')}: {self.review.get('decision')}"]
        lines += ["", "## Diff", "", "```diff", self.diff, "```", "", "## Timeline", ""]
        lines += [f"- {t}" for t in self.timeline]
        return "\n".join(lines) + "\n"


class PRStore:
    def __init__(self, path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def next_number(self) -> int:
        nums = [int(p.stem.split("-")[1]) for p in self.path.glob("PR-*.json")]
        return max(nums, default=0) + 1

    def save(self, pr: PullRequest) -> Path:
        base = self.path / f"PR-{pr.number:04d}"
        base.with_suffix(".json").write_text(json.dumps(asdict(pr), indent=2))
        base.with_suffix(".md").write_text(pr.markdown())
        return base.with_suffix(".md")
