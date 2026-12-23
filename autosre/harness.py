"""The agent harness.

The harness sits between the agent's decision logic and the world. The agent
can only act through tools registered here, and every call goes through the
same path:

  1. look up the tool (unknown tool -> refused)
  2. check the tool's budget (e.g. at most 2 observation windows)
  3. check the tool's gates (e.g. `merge_pull_request` needs `validated` and
     `staged`, plus `approved` when the playbook asks for approval)
  4. run the tool, measure how much simulated time it used
  5. append a trace record and print a one-line summary

Tools are grouped by what they may touch:
  read        observe production, never change it
  model       run the classifier or the rule baseline
  plan        choose a playbook, check preconditions
  git         write to a branch / open, close, merge or revert a pull request
  staging     run a copy of production
  human       ask a reviewer
  production  change production (only through the GitOps sync of main)
  report      write the report and emails

Because the gates live in the harness, not in the agent, a bug in the agent's
logic cannot skip validation or approval: the harness refuses the call and the
refusal is recorded in the trace.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


class PolicyViolation(RuntimeError):
    pass


@dataclass
class ToolSpec:
    name: str
    kind: str
    description: str
    fn: Callable
    requires: List[str] = field(default_factory=list)
    budget: Optional[int] = None


class Harness:
    def __init__(self, clock: Callable[[], int], echo: bool = True, printer=print) -> None:
        self.clock = clock
        self.echo = echo
        self.printer = printer
        self.tools: Dict[str, ToolSpec] = {}
        self.gates: set = set()
        self.used: Dict[str, int] = {}
        self.trace: List[dict] = []

    # ----------------------------------------------------------- registry
    def register(self, name: str, kind: str, description: str, fn: Callable,
                 requires=(), budget: Optional[int] = None) -> None:
        self.tools[name] = ToolSpec(name, kind, description, fn, list(requires), budget)

    def grant(self, gate: str) -> None:
        self.gates.add(gate)

    def require(self, tool: str, *gates: str) -> None:
        self.tools[tool].requires.extend(g for g in gates if g not in self.tools[tool].requires)

    # --------------------------------------------------------------- call
    def call(self, name: str, **kwargs):
        spec = self.tools.get(name)
        if spec is None:
            self._record(name, "?", kwargs, f"REFUSED: unknown tool", ok=False)
            raise PolicyViolation(f"unknown tool {name}")
        if spec.budget is not None and self.used.get(name, 0) >= spec.budget:
            self._record(name, spec.kind, kwargs, f"REFUSED: budget of {spec.budget} calls used", ok=False)
            raise PolicyViolation(f"{name}: budget exhausted")
        missing = [g for g in spec.requires if g not in self.gates]
        if missing:
            self._record(name, spec.kind, kwargs, f"REFUSED: missing gate(s) {missing}", ok=False)
            raise PolicyViolation(f"{name}: missing gate(s) {missing}")
        self.used[name] = self.used.get(name, 0) + 1
        t0 = self.clock()
        result = spec.fn(**kwargs)
        summary = result.get("summary", "") if isinstance(result, dict) else str(result)
        self._record(name, spec.kind, kwargs, summary, ok=True, t0=t0,
                     ok_flag=result.get("ok") if isinstance(result, dict) else None)
        return result

    def _record(self, name, kind, kwargs, summary, ok, t0=None, ok_flag=None) -> None:
        t0 = self.clock() if t0 is None else t0
        t1 = self.clock()
        rec = {"seq": len(self.trace) + 1, "tool": name, "kind": kind, "step_start": t0, "step_end": t1,
               "steps_used": t1 - t0, "args": {k: _short(v) for k, v in kwargs.items()},
               "result": summary, "allowed": ok}
        if ok_flag is not None:
            rec["outcome_ok"] = bool(ok_flag)
        self.trace.append(rec)
        if self.echo:
            mark = "  " if ok else "!!"
            flag = "" if ok_flag in (None, True) else "  [FAILED]"
            self.printer(f"{mark}[{rec['seq']:02d}] t={t0:>4} {kind:<10} {name:<22} {summary}{flag}")

    def describe(self) -> str:
        rows = []
        for t in self.tools.values():
            extra = []
            if t.requires:
                extra.append("needs " + "+".join(t.requires))
            if t.budget is not None:
                extra.append(f"max {t.budget} calls")
            rows.append(f"  {t.name:<22} {t.kind:<10} {t.description}"
                        + (f"  [{'; '.join(extra)}]" if extra else ""))
        return "\n".join(rows)

    def dump(self, path) -> None:
        with open(path, "w") as fh:
            json.dump({"gates": sorted(self.gates), "trace": self.trace}, fh, indent=2)


def _short(v):
    if isinstance(v, (int, float, bool)) or v is None:
        return v
    s = str(v)
    return s if len(s) <= 80 else s[:77] + "..."
