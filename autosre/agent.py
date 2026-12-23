"""The AutoSRE agent: observe -> decide -> act -> verify, through the harness.

The decision logic is in `Agent._run`. It never touches the simulator or Git
directly; every action is a harness tool call, so every step is gated,
budgeted, timed and traced.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from . import baseline, mail, monitor, validation
from .config import (MAX_WINDOWS, MIN_CONFIDENCE, PR_STEPS, REVIEW_STEPS, STEP_SECONDS,
                     VERIFY_STEPS, WINDOW)
from .gitrepo import GitError, PullRequest
from .harness import Harness, PolicyViolation
from .playbooks import Plan, PlanError, make_plan


# ------------------------------------------------------------------ reviewers
class SimulatedReviewer:
    """Used for repeated evaluation. Approves only when every check passed."""
    name = "simulated reviewer"

    def review(self, pr: PullRequest) -> tuple:
        ok = all(c["passed"] for c in pr.checks) and pr.staging.get("passed")
        return ok, "approved: all checks and staging passed" if ok else "rejected: a check failed"


class ConsoleReviewer:
    """A person at the keyboard approves or rejects the pull request."""
    name = "on-call engineer (console)"

    def review(self, pr: PullRequest) -> tuple:
        print("\n" + "=" * 70)
        print(f" APPROVAL NEEDED  PR #{pr.number}: {pr.title}")
        print(f" risk: {pr.risk}   files: {', '.join(pr.changed_files)}")
        for a in pr.proposed_action:
            print(f"   - {a}")
        for c in pr.checks:
            print(f"   [{'x' if c['passed'] else ' '}] {c['name']}")
        print(f"   [{'x' if pr.staging.get('passed') else ' '}] staging: {pr.staging.get('detail')}")
        print("=" * 70)
        try:
            ans = input(" Approve and merge? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        ok = ans in ("y", "yes")
        return ok, "approved at the console" if ok else "rejected at the console"


class RejectingReviewer:
    name = "reviewer who rejects (controlled case)"

    def review(self, pr: PullRequest) -> tuple:
        return False, "rejected: reviewer does not accept the change"


# ------------------------------------------------------------------ incident
@dataclass
class Incident:
    request: mail.IncidentRequest
    status: str = "open"            # resolved | no_incident | handover | rolled_back
    reason: str = ""
    windows: List[list] = field(default_factory=list)
    symptoms: List[str] = field(default_factory=list)
    ranking: List[tuple] = field(default_factory=list)
    top_features: List[tuple] = field(default_factory=list)
    baseline: str = ""
    plan: Optional[Plan] = None
    pr: Optional[PullRequest] = None
    t_received: int = 0
    t_end: int = 0
    t_verified: Optional[int] = None
    operations: List[str] = field(default_factory=list)
    emails: List[str] = field(default_factory=list)
    trace: List[dict] = field(default_factory=list)
    report_path: str = ""

    @property
    def label(self) -> str:
        return self.ranking[0][0] if self.ranking else ""

    @property
    def confidence(self) -> float:
        return self.ranking[0][1] if self.ranking else 0.0

    @property
    def window(self) -> list:
        return self.windows[-1] if self.windows else []


class Agent:
    def __init__(self, lab, model, reviewer=None, min_confidence: float = MIN_CONFIDENCE,
                 echo: bool = True, printer=print, hooks: Optional[Dict[str, Callable]] = None,
                 write_files: bool = True) -> None:
        self.lab, self.model = lab, model
        self.reviewer = reviewer or SimulatedReviewer()
        self.min_confidence = min_confidence
        self.echo, self.printer = echo, printer
        self.hooks = hooks or {}
        self.write_files = write_files

    @property
    def prod(self):
        return self.lab.cluster

    # ============================================================ main loop
    def handle(self, request: mail.IncidentRequest) -> Incident:
        inc = Incident(request=request, t_received=self.prod.t)
        H = Harness(clock=lambda: self.prod.t, echo=self.echo, printer=self.printer)
        self._register_tools(H, inc)
        try:
            self._run(H, inc)
        except PolicyViolation as e:
            self._finish(inc, "handover", f"harness refused an action ({e})")
        except GitError as e:
            self._finish(inc, "handover", f"git error: {e}")
        H.call("notify")
        H.call("write_report", harness=H)
        return inc

    def _run(self, H: Harness, inc: Incident) -> None:
        H.call("read_request")
        H.call("collect_window")
        H.call("check_symptoms")
        if not inc.symptoms:
            return self._finish(inc, "no_incident", "no monitoring rule is breached in the window; request closed")

        H.call("classify")
        while inc.confidence < self.min_confidence and H.used.get("collect_window", 0) < MAX_WINDOWS:
            H.call("collect_window")
            H.call("check_symptoms")
            H.call("classify")
        H.call("rule_baseline")
        if inc.confidence < self.min_confidence:
            return self._finish(inc, "handover", f"low confidence after {H.used['collect_window']} windows "
                                f"({inc.label} {inc.confidence:.2f} < {self.min_confidence}); "
                                f"evidence kept for manual investigation")
        if inc.label == "healthy":
            return self._finish(inc, "handover", "symptoms present but the classifier sees a healthy "
                                "pattern; needs a person")

        if not H.call("select_playbook")["ok"]:
            return self._finish(inc, "handover", inc.reason)
        H.call("create_branch")
        H.call("open_pull_request")
        if not H.call("run_validation")["ok"]:
            H.call("close_pull_request", why="validation failed")
            return self._finish(inc, "handover", "proposed change failed validation; PR closed")
        if not H.call("staging_test")["ok"]:
            H.call("close_pull_request", why="staging did not recover")
            return self._finish(inc, "handover", "staging copy did not recover with the change; PR closed")
        if inc.plan.requires_approval:
            if not H.call("request_approval")["ok"]:
                H.call("close_pull_request", why="reviewer rejected")
                return self._finish(inc, "handover", f"reviewer rejected the change; PR closed")
        H.call("merge_pull_request")
        H.call("apply_to_production")
        if "after_apply" in self.hooks:
            self.hooks["after_apply"](self.lab)
        if H.call("verify_recovery")["ok"]:
            return self._finish(inc, "resolved", "service recovered and stayed healthy in the verification window")
        H.call("revert_change")
        note = "" if inc.plan.reversible else " (the cleanup itself cannot be undone)"
        return self._finish(inc, "rolled_back", f"verification failed; merge reverted and config restored{note}")

    def _finish(self, inc: Incident, status: str, reason: str) -> None:
        inc.status, inc.reason, inc.t_end = status, reason, self.prod.t

    # ============================================================== tools
    def _register_tools(self, H: Harness, inc: Incident) -> None:
        lab, prod = self.lab, self.prod

        def read_request():
            r = inc.request
            return {"summary": r.summary()}

        def collect_window():
            prod.run(WINDOW)
            w = prod.window(WINDOW)
            inc.windows.append(w)
            s = w[-1]["metrics"]
            logs = sum(len(x["logs"]) for x in w)
            return {"summary": f"{len(w)} samples x 3 services, {logs} log lines; now gw err "
                               f"{s['gateway']['error_rate']:.1%}, orders err {s['orders']['error_rate']:.1%}, "
                               f"disk {s['database']['disk_pct']:.1f}%"}

        def check_symptoms():
            inc.symptoms = monitor.symptoms(inc.window)
            return {"ok": bool(inc.symptoms),
                    "summary": f"breached: {', '.join(inc.symptoms)}" if inc.symptoms else "no rule breached"}

        def classify():
            inc.ranking = self.model.rank(inc.window)
            inc.top_features = self.model.top_features(inc.window, inc.label)
            top3 = ", ".join(f"{l} {p:.2f}" for l, p in inc.ranking[:3])
            verdict = "accept" if inc.confidence >= self.min_confidence else "below threshold"
            return {"summary": f"{top3}  ({verdict} {self.min_confidence})"}

        def rule_baseline():
            inc.baseline = baseline.diagnose(inc.window)
            agree = "agrees" if inc.baseline == inc.label else "disagrees"
            return {"summary": f"rule baseline says {inc.baseline} ({agree}; recorded only)"}

        def select_playbook():
            try:
                plan = make_plan(inc.label, lab.repo, inc.window, inc.request.id)
            except PlanError as e:
                inc.reason = str(e)
                return {"ok": False, "summary": str(e)}
            if "tamper_plan" in self.hooks:
                self.hooks["tamper_plan"](plan)
            inc.plan = plan
            if plan.requires_approval:
                H.require("merge_pull_request", "approved")
            return {"ok": True, "summary": f"{plan.playbook} (risk {plan.risk}, approval "
                                           f"{'required' if plan.requires_approval else 'not required'}): "
                                           f"{plan.actions[0]}"}

        def create_branch():
            branch = f"autosre/{inc.request.id.lower()}-{inc.plan.fault.replace('_', '-')}"
            lab.repo.checkout("main")
            lab.repo.checkout(branch, create=True)
            for rel, obj in inc.plan.files.items():
                lab.repo.write_file(rel, obj)
            sha = lab.repo.commit(f"{inc.request.id}: {inc.plan.actions[0]}")
            lab.repo.checkout("main")
            prod.run(PR_STEPS)
            inc.pr = PullRequest(number=lab.prs.next_number(), incident=inc.request.id,
                                 title=f"{inc.request.id}: {inc.plan.playbook} on {inc.plan.component}",
                                 branch=branch, risk=inc.plan.risk, requires_approval=inc.plan.requires_approval)
            return {"summary": f"branch {branch} @ {sha[:8]}"}

        def open_pull_request():
            pr = inc.pr
            pr.diagnosis = {"fault": inc.label, "component": inc.plan.component,
                            "confidence": round(inc.confidence, 3), "rule baseline": inc.baseline,
                            "model": getattr(self.model, "meta", {}).get("version", "classifier.json")}
            pr.evidence = [f"breached rules: {', '.join(inc.symptoms)}"] + inc.plan.preconditions + \
                          [f"feature {n} pushed the score up by {v:.2f}" for n, v in inc.top_features[:3]]
            pr.proposed_action = list(inc.plan.actions)
            pr.changed_files = lab.repo.changed_files("main", pr.branch)
            pr.diff = lab.repo.diff("main", pr.branch)
            pr.timeline.append(f"t={prod.t} opened by autosre-agent")
            self._save_pr(pr)
            return {"summary": f"PR #{pr.number} opened ({len(pr.changed_files)} file(s))"}

        def run_validation():
            inc.pr.checks = validation.run_checks(lab.repo, inc.pr.branch, inc.plan)
            ok = all(c["passed"] for c in inc.pr.checks)
            if ok:
                H.grant("validated")
            failed = [c["name"] + ": " + c["detail"] for c in inc.pr.checks if not c["passed"]]
            inc.pr.timeline.append(f"t={prod.t} validation {'passed' if ok else 'failed'}")
            self._save_pr(inc.pr)
            return {"ok": ok, "summary": f"{sum(c['passed'] for c in inc.pr.checks)}/{len(inc.pr.checks)} checks "
                                         f"passed" + (f"; {failed[0]}" if failed else "")}

        def staging_test():
            res = validation.staging_test(lab, inc.pr.branch)
            prod.run(validation.STAGING_STEPS)       # production keeps running meanwhile
            inc.pr.staging = res
            if res["passed"]:
                H.grant("staged")
            inc.pr.timeline.append(f"t={prod.t} staging {'passed' if res['passed'] else 'failed'}")
            self._save_pr(inc.pr)
            return {"ok": res["passed"], "summary": res["detail"]}

        def request_approval():
            ok, decision = self.reviewer.review(inc.pr)
            prod.run(REVIEW_STEPS)
            inc.pr.review = {"reviewer": self.reviewer.name, "decision": decision}
            if ok:
                H.grant("approved")
            inc.pr.timeline.append(f"t={prod.t} {decision}")
            self._save_pr(inc.pr)
            return {"ok": ok, "summary": f"{self.reviewer.name}: {decision}"}

        def close_pull_request(why: str):
            inc.pr.status = "closed"
            inc.pr.timeline.append(f"t={prod.t} closed: {why}")
            self._save_pr(inc.pr)
            return {"summary": f"PR #{inc.pr.number} closed ({why}); branch kept for review"}

        def merge_pull_request():
            sha = lab.repo.merge(inc.pr.branch, f"Merge PR #{inc.pr.number}: {inc.pr.title}")
            inc.pr.status, inc.pr.merge_sha = "merged", sha
            H.grant("merged")
            inc.pr.timeline.append(f"t={prod.t} merged as {sha[:8]}")
            self._save_pr(inc.pr)
            how = "after approval" if inc.plan.requires_approval else "automatically (low risk)"
            return {"summary": f"merged into main {how} @ {sha[:8]}"}

        def apply_to_production():
            ops = lab.sync()
            inc.operations += ops
            H.grant("applied")
            return {"summary": "GitOps sync applied main to production" + (f"; {'; '.join(ops)}" if ops else "")}

        def verify_recovery():
            prod.run(VERIFY_STEPS)
            ok = monitor.healthy(prod.history, 3)
            if ok:
                inc.t_verified = prod.t
            s = prod.history[-1]["metrics"]
            return {"ok": ok, "summary": f"{'healthy' if ok else 'NOT healthy'} after {VERIFY_STEPS} steps: "
                                         f"gw err {s['gateway']['error_rate']:.1%}, p95 "
                                         f"{s['gateway']['latency_ms']:.0f} ms, orders err "
                                         f"{s['orders']['error_rate']:.1%}, disk {s['database']['disk_pct']:.1f}%"}

        def revert_change():
            sha = lab.repo.revert_merge(inc.pr.merge_sha, f"Revert PR #{inc.pr.number}: verification failed")
            lab.sync()
            inc.pr.status, inc.pr.revert_sha = "reverted", sha
            inc.pr.timeline.append(f"t={prod.t} reverted as {sha[:8]}")
            self._save_pr(inc.pr)
            return {"summary": f"merge reverted @ {sha[:8]} and main re-applied"}

        def notify():
            from .report import notification_emails
            msgs = notification_emails(inc)
            for name, text in msgs:
                if self.write_files:
                    mail.save(lab.outbox, name, text)
                inc.emails.append(name)
            return {"summary": f"{len(msgs)} email(s) written to outbox: {', '.join(n for n, _ in msgs)}"}

        def write_report(harness):
            from .report import write_report as _write
            inc.trace = harness.trace
            if self.write_files:
                inc.report_path = str(_write(inc, lab, harness))
                harness.dump(lab.reports / f"{inc.request.id}.trace.json")
            return {"summary": f"status {inc.status}: {inc.reason}"}

        R = H.register
        R("read_request", "read", "parse the incoming request", read_request)
        R("collect_window", "read", f"collect {WINDOW} steps of metrics and logs", collect_window,
          budget=MAX_WINDOWS)
        R("check_symptoms", "read", "confirm the problem with the monitoring rules", check_symptoms)
        R("classify", "model", "rank the known faults with the trained classifier", classify)
        R("rule_baseline", "model", "rule-based diagnosis, recorded for comparison", rule_baseline)
        R("select_playbook", "plan", "pick the playbook and check its preconditions", select_playbook)
        R("create_branch", "git", "write the change on a new branch and commit", create_branch)
        R("open_pull_request", "git", "create the local pull request record", open_pull_request)
        R("run_validation", "git", "schema, replica limit, scope and key checks", run_validation)
        R("staging_test", "staging", f"run a copy of production with the change", staging_test,
          requires=["validated"])
        R("request_approval", "human", "ask the reviewer to approve", request_approval,
          requires=["validated", "staged"])
        R("close_pull_request", "git", "close the PR without merging", close_pull_request)
        R("merge_pull_request", "git", "merge the PR into main", merge_pull_request,
          requires=["validated", "staged"])
        R("apply_to_production", "production", "GitOps sync of main to production", apply_to_production,
          requires=["merged"], budget=1)
        R("verify_recovery", "read", f"watch production for {VERIFY_STEPS} steps", verify_recovery,
          requires=["applied"])
        R("revert_change", "git", "revert the merge and re-apply main", revert_change,
          requires=["merged"])
        R("notify", "report", "write emails to the outbox", notify)
        R("write_report", "report", "write the incident report and trace", write_report)
        self.harness = H

    def _save_pr(self, pr: PullRequest) -> None:
        if self.write_files:
            self.lab.prs.save(pr)
