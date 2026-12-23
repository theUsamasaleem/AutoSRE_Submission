"""AutoSRE command line.

    python -m autosre generate            build the dataset (SQLite + CSV)
    python -m autosre dataset             show what is in the database
    python -m autosre train               train the classifier
    python -m autosre reset               fresh lab (production + config repo)
    python -m autosre inject disk_full    break production
    python -m autosre status              what production looks like now
    python -m autosre email --file F      hand an email to the agent (or paste it)
    python -m autosre inbox               process every new .eml in lab/mail/inbox
    python -m autosre watch               wait for the monitor to raise an alert email
    python -m autosre demo disk_full      reset + inject + alert + agent, in one go
    python -m autosre tools               list the harness tools and their gates
    python -m autosre safeguards          run the controlled failure cases with full traces
    python -m autosre evaluate            all evaluation numbers -> results/
    python -m autosre scenarios           run all 16 test scenarios (fault x email x approval)
    python -m autosre web                 web page: paste an email, watch the agent work
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import mail, monitor
from .agent import Agent, ConsoleReviewer, RejectingReviewer, SimulatedReviewer
from .config import FAULTS, LAB_DIR, MODEL_PATH, SAMPLES_DIR, STEP_SECONDS
from .lab import Lab

BAR = "-" * 78


def banner(text: str) -> None:
    print(f"\n{BAR}\n {text}\n{BAR}")


def load_model():
    from .model import SoftmaxClassifier
    if not MODEL_PATH.exists():
        sys.exit("No trained model. Run:  python -m autosre generate  &&  python -m autosre train")
    return SoftmaxClassifier.load(MODEL_PATH)


def reviewer_from(args):
    if getattr(args, "reject", False):
        return RejectingReviewer()
    if getattr(args, "auto_approve", False):
        return SimulatedReviewer()
    return ConsoleReviewer()


def show_status(lab: Lab) -> None:
    c = lab.cluster
    if not c.history:
        c.step()
    s = c.history[-1]["metrics"]
    print(f" step {c.t}  (~{c.t * STEP_SECONDS // 60} min of simulated time)")
    print(f" gateway : rps {s['gateway']['rps']:6.1f}  error {s['gateway']['error_rate']:6.1%}  "
          f"p95 {s['gateway']['latency_ms']:6.0f} ms  cpu {s['gateway']['cpu_pct']:5.1f}%  "
          f"replicas {s['gateway']['replicas']}")
    print(f" orders  : rps {s['orders']['rps']:6.1f}  error {s['orders']['error_rate']:6.1%}  "
          f"p95 {s['orders']['latency_ms']:6.0f} ms  cpu {s['orders']['cpu_pct']:5.1f}%  "
          f"restarts {s['orders']['restarts']}")
    print(f" database: disk {s['database']['disk_pct']:5.1f}%  error {s['database']['error_rate']:6.1%}  "
          f"latency {s['database']['latency_ms']:5.1f} ms")
    al = monitor.firing(c.history)
    print(" alerts  : " + ("; ".join(a.text() for a in al) if al else "none firing"))
    recent = [l for smp in c.history[-3:] for l in smp["logs"] if l["level"] != "INFO"][-4:]
    for l in recent:
        print(f"   log t={l['t']} {l['component']:<8} {l['level']:<5} {l['message']}")


def handle_email_text(lab: Lab, text: str, args, file_name: str = None, reviewer=None):
    model = load_model()
    parsed = mail.parse_email(text)
    req = mail.to_request(parsed, lab.next_incident_id(), lab.cluster.t, file=file_name)
    banner(f"EMAIL RECEIVED -> {req.id}")
    print(f" From: {parsed['sender']}\n Subject: {parsed['subject']}")
    print(f" Read by the intake rules: source={req.source}, service hint={req.service_hint}, "
          f"symptoms={req.symptoms}, priority={req.priority}")
    print(" (The email only starts the investigation. The diagnosis comes from telemetry.)")
    banner("AGENT HARNESS TRACE  (every action is a gated tool call)")
    agent = Agent(lab, model, reviewer=reviewer or reviewer_from(args))
    inc = agent.handle(req)
    lab.save()
    banner(f"RESULT {inc.request.id}: {inc.status.upper()}")
    print(f" {inc.reason}")
    inj = lab.state.get("injected")
    if inj:
        print(f" detection: {req.received_step - inj['step']} steps after the fault started")
        if inc.t_verified is not None:
            rec = inc.t_verified - inj["step"]
            print(f" recovery : {rec} steps after the fault started (~{rec * STEP_SECONDS / 60:.1f} min)")
        print(f" (hidden ground truth, for checking only: {inj['fault']}, severity {inj['severity']})")
    print(f" report   : {inc.report_path}")
    print(f" trace    : {lab.reports / (inc.request.id + '.trace.json')}")
    if inc.pr:
        print(f" PR record: {lab.prs.path / f'PR-{inc.pr.number:04d}.md'}")
    print(f" emails   : " + ", ".join(str(lab.outbox / e) for e in inc.emails))
    return inc


def cmd_generate(args):
    from .dataset import generate, summary
    banner("Generating dataset from the simulator")
    generate()
    print(summary())


def cmd_dataset(args):
    from .dataset import summary
    from .config import DB_PATH
    print(summary())
    print(f"\n database file: {DB_PATH}")
    print(" try:  sqlite3 data/autosre.db \"SELECT label, COUNT(*) FROM runs GROUP BY label;\"")


def cmd_train(args):
    from .train import train
    banner("Training the classifier (NumPy multinomial logistic regression)")
    train()


def cmd_reset(args):
    lab = Lab.create(LAB_DIR, seed=args.seed)
    print(f"Fresh lab at {lab.root} (seed {args.seed}); production is healthy.")
    show_status(lab)


def cmd_inject(args):
    lab = Lab.open(LAB_DIR)
    sev = lab.inject(args.fault, args.severity)
    print(f"Injected {args.fault} (severity {sev:.2f}) at step {lab.cluster.t}.")
    if args.no_wait:
        lab.save()
        return
    alert = monitor.watch(lab.cluster, 150)
    if alert:
        print(f"Symptoms are now visible (step {lab.cluster.t}). The monitor has NOT emailed yet;")
        print("you can paste a user email with `python -m autosre email`, or run `python -m autosre watch`.")
    lab.save()
    show_status(lab)


def cmd_status(args):
    lab = Lab.open(LAB_DIR)
    show_status(lab)
    print("\n config repo history:")
    print("   " + lab.repo.log().replace("\n", "\n   "))


def cmd_email(args):
    lab = Lab.open(LAB_DIR)
    if args.file:
        text = Path(args.file).read_text()
    else:
        print("Paste the email (headers optional). Finish with a line containing only a dot '.' "
              "or press Ctrl-D:")
        lines = []
        for line in sys.stdin:
            if line.rstrip("\n") == ".":
                break
            lines.append(line)
        text = "".join(lines)
    if not text.strip():
        sys.exit("empty email")
    name = Path(args.file).name if args.file else f"pasted-{lab.state['next_incident']:04d}.eml"
    mail.save(lab.inbox, name if name.endswith(".eml") else name + ".eml", text)
    handle_email_text(lab, text, args, name)


def cmd_inbox(args):
    lab = Lab.open(LAB_DIR)
    done = set(lab.state.get("processed", []))
    new = [p for p in sorted(lab.inbox.glob("*.eml")) if p.name not in done]
    if not new:
        print(f"No new emails in {lab.inbox}")
        return
    for p in new:
        handle_email_text(lab, p.read_text(), args, p.name)
        lab.state.setdefault("processed", []).append(p.name)
        lab.save()


def cmd_watch(args):
    lab = Lab.open(LAB_DIR)
    banner(f"MONITOR watching production (rules fire after 2 consecutive breaches)")
    alert = monitor.watch(lab.cluster, args.max_steps)
    if not alert:
        lab.save()
        print(f"No alert in {args.max_steps} steps. Production looks healthy.")
        return
    print(f" ALERT at step {alert.t}: {alert.text()}")
    text = mail.alert_email(alert, lab.cluster)
    name = f"alert-{alert.rule}-t{alert.t}.eml"
    mail.save(lab.inbox, name, text)
    mail.save(lab.outbox, name, text)
    print(f" alert email written to {lab.inbox / name}")
    lab.state.setdefault("processed", []).append(name)
    handle_email_text(lab, text, args, name)


def cmd_demo(args):
    banner(f"DEMO: {args.scenario}")
    lab = Lab.create(LAB_DIR, seed=args.seed)
    print(" 1) production is healthy:")
    show_status(lab)
    sev = lab.inject(args.scenario, args.severity)
    print(f"\n 2) fault injected: {args.scenario} (severity {sev:.2f}) at step {lab.cluster.t}")
    lab.save()
    if args.email:
        alert = monitor.watch(lab.cluster, 150)
        print(f" 3) symptoms visible at step {lab.cluster.t}; a user email arrives:")
        lab.save()
        handle_email_text(lab, Path(args.email).read_text(), args, Path(args.email).name)
    else:
        print(" 3) waiting for the monitoring rule ...")
        args.max_steps = 200
        cmd_watch(args)


def cmd_tools(args):
    model = load_model()
    from .harness import Harness
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    lab = Lab.create(tmp / "lab", seed=0)
    agent = Agent(lab, model, echo=False, write_files=False)
    from .agent import Incident
    req = mail.to_request(mail.parse_email("test"), "INC-0000", 0)
    agent._register_tools(Harness(clock=lambda: 0, echo=False), Incident(request=req))
    print("Harness tools (name, kind, purpose, [gates / budget]):\n")
    print(agent.harness.describe())
    print("\nGates are granted only by the tool that proves them: run_validation -> validated,")
    print("staging_test -> staged, request_approval -> approved, merge_pull_request -> merged,")
    print("apply_to_production -> applied. The cleanup playbook adds 'approved' to the merge gate.")


def cmd_safeguards(args):
    from .evaluate import SAFEGUARD_CASES, run_episode
    model = load_model()
    for name, fault, hooks, reviewer, sev in SAFEGUARD_CASES:
        banner(f"CONTROLLED CASE: {name}")
        r = run_episode(700_000, fault, model, reviewer=reviewer, hooks=hooks, severity=sev, echo=True)
        print(f" => status {r.get('status')}: {r.get('reason')}")
    banner("CONTROLLED CASE: agent tries to merge without validation")
    import tempfile
    from .agent import Incident
    from .harness import Harness, PolicyViolation
    lab = Lab.create(Path(tempfile.mkdtemp()) / "lab", seed=0)
    agent = Agent(lab, model, write_files=False)
    req = mail.to_request(mail.parse_email("test"), "INC-0000", 0)
    H = Harness(clock=lambda: lab.cluster.t)
    agent._register_tools(H, Incident(request=req))
    try:
        H.call("merge_pull_request")
    except PolicyViolation as e:
        print(f" => harness refused: {e}")


def cmd_scenarios(args):
    from .scenarios import run_all
    banner("TEST SCENARIOS: fault x email x approval (each in a temporary lab)")
    run_all(load_model())


def cmd_web(args):
    from .web import serve
    serve(args.port)


def cmd_evaluate(args):
    from .evaluate import evaluate
    evaluate(runs_per_fault=args.runs)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m autosre", description="AutoSRE simulation agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_review(sp):
        g = sp.add_mutually_exclusive_group()
        g.add_argument("--auto-approve", action="store_true", help="simulated reviewer instead of the console")
        g.add_argument("--reject", action="store_true", help="reviewer rejects (controlled case)")

    sub.add_parser("generate").set_defaults(fn=cmd_generate)
    sub.add_parser("dataset").set_defaults(fn=cmd_dataset)
    sub.add_parser("train").set_defaults(fn=cmd_train)
    sp = sub.add_parser("reset"); sp.add_argument("--seed", type=int, default=1); sp.set_defaults(fn=cmd_reset)
    sp = sub.add_parser("inject"); sp.add_argument("fault", choices=FAULTS + ["memory_leak"])
    sp.add_argument("--severity", type=float); sp.add_argument("--no-wait", action="store_true")
    sp.set_defaults(fn=cmd_inject)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sp = sub.add_parser("email"); sp.add_argument("--file"); add_review(sp); sp.set_defaults(fn=cmd_email)
    sp = sub.add_parser("inbox"); add_review(sp); sp.set_defaults(fn=cmd_inbox)
    sp = sub.add_parser("watch"); sp.add_argument("--max-steps", type=int, default=200); add_review(sp)
    sp.set_defaults(fn=cmd_watch)
    sp = sub.add_parser("demo"); sp.add_argument("scenario", choices=FAULTS + ["memory_leak"])
    sp.add_argument("--email", help="use this email as the trigger instead of the alert")
    sp.add_argument("--severity", type=float); sp.add_argument("--seed", type=int, default=1)
    add_review(sp); sp.set_defaults(fn=cmd_demo)
    sub.add_parser("tools").set_defaults(fn=cmd_tools)
    sub.add_parser("safeguards").set_defaults(fn=cmd_safeguards)
    sub.add_parser("scenarios").set_defaults(fn=cmd_scenarios)
    sp = sub.add_parser("web"); sp.add_argument("--port", type=int, default=8000); sp.set_defaults(fn=cmd_web)
    sp = sub.add_parser("evaluate"); sp.add_argument("--runs", type=int, default=20); sp.set_defaults(fn=cmd_evaluate)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
