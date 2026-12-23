"""Evaluation on held-out simulated runs (Table 1 of the proposal) plus the
time comparison against a manual response and the controlled safeguard cases.

All fault episodes use the test seeds, so the system state up to the moment of
injection is exactly the one stored in the test split of the database.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import baseline, mail, monitor
from .agent import Agent, RejectingReviewer, SimulatedReviewer
from .config import (DB_PATH, FAULTS, LABELS, MIN_CONFIDENCE, MODEL_PATH, RESULTS_DIR, SEVERITY, STEP_SECONDS,
                     TEST_RUNS_PER_LABEL, TEST_SEED_BASE, VERIFY_STEPS, WINDOW)
from .dataset import MAX_WAIT, load_split, simulate_run
from .features import vector
from .lab import Lab
from .model import SoftmaxClassifier, metrics

# Manual response profiles, in minutes. These are ASSUMPTIONS chosen by the
# authors to represent a person doing the same work by hand (acknowledge the
# page, investigate, prepare + review + deploy the change). They are not
# measured values.
MANUAL_PROFILES = {
    "fast team":    {"acknowledge": 2,  "investigate": 8,  "change_and_deploy": 10},
    "typical team": {"acknowledge": 5,  "investigate": 15, "change_and_deploy": 15},
    "slow / night": {"acknowledge": 15, "investigate": 30, "change_and_deploy": 30},
}


# Milder faults than anything in the training data (distribution shift test)
MILD_SEVERITY = {"missing_config": (0.15, 0.45), "traffic_overload": (1.35, 2.0), "disk_full": (0.2, 0.4)}


def test_seed(label: str, k: int) -> int:
    return TEST_SEED_BASE + LABELS.index(label) * 1000 + k


def failed_requests(history: List[dict], start: int, end: Optional[int]) -> float:
    total = 0.0
    for s in history:
        if s["t"] < start or (end is not None and s["t"] >= end):
            continue
        g, o = s["metrics"]["gateway"], s["metrics"]["orders"]
        ok = (1 - g["error_rate"]) * (1 - o["error_rate"])
        total += g["rps"] * STEP_SECONDS * (1 - ok)
    return total


def _start_episode(root: Path, seed: int, fault: str, severity: Optional[float] = None, sev_range=None):
    meta_rng = np.random.default_rng(seed + 7_777)          # same order as dataset.simulate_run
    noise = float(meta_rng.uniform(0.8, 1.2))
    warm = int(meta_rng.integers(15, 30))
    lo, hi = sev_range or SEVERITY[fault]
    sev = float(meta_rng.uniform(lo, hi)) if severity is None else severity
    lab = Lab.create(root, seed=seed, noise=noise, warmup=warm)
    lab.inject(fault, sev)
    return lab


def run_episode(seed: int, fault: str, model, reviewer=None, hooks=None, severity=None,
                echo: bool = False, sev_range=None) -> dict:
    root = Path(tempfile.mkdtemp(prefix="autosre-ep-"))
    try:
        lab = _start_episode(root, seed, fault, severity, sev_range)
        inj = lab.state["injected"]["step"]
        alert = monitor.watch(lab.cluster, MAX_WAIT)
        row = {"seed": seed, "fault": fault, "severity": lab.state["injected"]["severity"],
               "inject_step": inj}
        if not alert:
            row.update(status="not_detected", detected=False)
            return row
        req = mail.to_request(mail.parse_email(mail.alert_email(alert, lab.cluster)),
                              lab.next_incident_id(), lab.cluster.t)
        agent = Agent(lab, model, reviewer=reviewer or SimulatedReviewer(), echo=echo,
                      hooks=hooks, write_files=False)
        inc = agent.handle(req)
        lab.cluster.run(VERIFY_STEPS * 2)                    # does it stay healthy afterwards?
        healthy_after = monitor.healthy(lab.cluster.history, 3)
        row.update(detected=True, alert_rule=alert.rule, detection_steps=req.received_step - inj,
                   predicted=inc.label, confidence=round(inc.confidence, 3), baseline=inc.baseline,
                   status=inc.status, reason=inc.reason, pr_status=inc.pr.status if inc.pr else "",
                   reviewed=bool(inc.pr and inc.pr.review),
                   wrong_fix_merged=bool(inc.pr and inc.pr.merge_sha and inc.label != fault),
                   recovery_steps=(inc.t_verified - inj) if inc.t_verified is not None else None,
                   healthy_after=healthy_after,
                   failed_requests=round(failed_requests(lab.cluster.history, inj, inc.t_verified)),
                   tools_called=len(inc.trace))
        return row
    finally:
        shutil.rmtree(root, ignore_errors=True)


def manual_episode(seed: int, fault: str, delay_steps: int) -> dict:
    """Same episode, but a person applies the correct fix `delay_steps` after the alert."""
    root = Path(tempfile.mkdtemp(prefix="autosre-man-"))
    try:
        lab = _start_episode(root, seed, fault)
        c = lab.cluster
        inj = lab.state["injected"]["step"]
        alert = monitor.watch(c, MAX_WAIT)
        if not alert:
            return {"recovery_steps": None}
        c.run(delay_steps)
        if fault == "missing_config":
            c.config["orders"]["db_url"] = "postgres://database:5432/orders"
        elif fault == "traffic_overload":
            gw = c.config["gateway"]
            peak = max(s["metrics"]["gateway"]["rps"] for s in c.window(WINDOW))
            gw["replicas"] = min(gw["max_replicas"], max(gw["replicas"] + 1,
                                 math.ceil(peak / (gw["capacity_per_replica_rps"] * 0.7))))
        elif fault == "disk_full":
            c.run_operation("manual-cleanup", {"action": "database_cleanup"})
        for _ in range(60):
            c.run(VERIFY_STEPS)
            if monitor.healthy(c.history, 3):
                break
        rec = c.t - inj if monitor.healthy(c.history, 3) else None
        return {"recovery_steps": rec, "failed_requests": round(failed_requests(c.history, inj, c.t))}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def healthy_episode(seed: int, model) -> dict:
    """No fault: does the monitor raise a false alarm? Does a false email get closed?"""
    root = Path(tempfile.mkdtemp(prefix="autosre-ok-"))
    try:
        meta_rng = np.random.default_rng(seed + 7_777)
        noise = float(meta_rng.uniform(0.8, 1.2))
        lab = Lab.create(root, seed=seed, noise=noise, warmup=int(meta_rng.integers(15, 30)))
        alert = monitor.watch(lab.cluster, 120)
        text = ("From: Ali Raza <ali.raza@customer.example>\nTo: support@lab.local\n"
                "Subject: website feels slow\n\nHi, your website seems slow today and checkout "
                "failed once for me. Can you check?\n")
        req = mail.to_request(mail.parse_email(text), lab.next_incident_id(), lab.cluster.t)
        inc = Agent(lab, model, echo=False, write_files=False).handle(req)
        return {"seed": seed, "false_alarm": bool(alert), "alert_rule": alert.rule if alert else "",
                "email_outcome": inc.status, "changes_made": bool(inc.pr and inc.pr.status == "merged")}
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------- safeguards
def _tamper_replicas(plan):
    rel = plan.allowed_files[0]
    plan.files[rel]["replicas"] = 12          # beyond the limit of 6


def _surge(lab):
    lab.cluster.surge = 2.6                   # a second traffic wave hits production only


SAFEGUARD_CASES = [
    ("unknown fault -> handover", "memory_leak", {}, None, None),
    ("invalid change -> rejected by validation", "traffic_overload", {"tamper_plan": _tamper_replicas}, None, None),
    ("fix too small -> rejected by staging", "traffic_overload", {}, None, 7.0),
    ("reviewer rejects cleanup", "disk_full", {}, RejectingReviewer(), None),
    ("second surge after merge -> rollback", "traffic_overload", {"after_apply": _surge}, None, None),
]


def safeguards(model, seeds=(0, 1, 2, 3, 4)) -> List[dict]:
    rows = []
    for name, fault, hooks, reviewer, sev in SAFEGUARD_CASES:
        for k in seeds:
            label = fault if fault in LABELS else "healthy"
            seed = 500_000 + LABELS.index(label) * 1000 + k if fault in LABELS else 600_000 + k
            r = run_episode(seed, fault, model, reviewer=reviewer, hooks=hooks, severity=sev)
            rows.append({"case": name, "seed": seed, "fault": fault, "predicted": r.get("predicted"),
                         "confidence": r.get("confidence"), "status": r.get("status"),
                         "pr_status": r.get("pr_status"), "reason": r.get("reason"),
                         "healthy_after": r.get("healthy_after")})
    return rows


# ---------------------------------------------------------------- main
def _stress_windows(noise: float, log_loss: float, mild: bool = False):
    """Windows for a harder condition. Fault runs where no alert fired are skipped,
    because the agent would never have been asked to diagnose them."""
    W, y = [], []
    for label in LABELS:
        for k in range(TEST_RUNS_PER_LABEL):
            rng = MILD_SEVERITY.get(label) if mild else None
            meta, _, w = simulate_run(test_seed(label, k), label, noise=noise, log_loss=log_loss,
                                      severity_range=rng)
            if label != "healthy" and meta["alert_step"] is None:
                continue
            W.append(w)
            y.append(label)
    return W, y


def evaluate(verbose: bool = True, runs_per_fault: int = TEST_RUNS_PER_LABEL) -> dict:
    say = print if verbose else (lambda *a, **k: None)
    model = SoftmaxClassifier.load(MODEL_PATH)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict = {"generated": datetime.now().isoformat(timespec="seconds"), "step_seconds": STEP_SECONDS}

    # 1. diagnosis accuracy on the held-out split
    say("[1/5] classifier on held-out test windows")
    Xt, yt = load_split("test", DB_PATH)
    pred_model = model.predict(Xt)
    # baseline works on raw windows: rebuild them from the simulator with the same seeds
    pred_base = []
    for label in LABELS:
        for k in range(TEST_RUNS_PER_LABEL):
            _, _, w = simulate_run(test_seed(label, k), label)
            pred_base.append(baseline.diagnose(w))
    out["classifier"] = {"model": metrics(yt, pred_model), "rule_baseline": metrics(yt, pred_base)}
    stress = {}
    for name, nz, ll, mild in [("noise x3 + 80% of logs lost", 3.0, 0.8, False),
                               ("milder faults than training", 1.0, 0.0, True),
                               ("milder faults + noise x3 + 80% logs lost", 3.0, 0.8, True)]:
        Ws, ys = _stress_windows(nz, ll, mild)
        ranks = [model.rank(w) for w in Ws]
        pm = [r[0][0] for r in ranks]
        mm, bm = metrics(ys, pm), metrics(ys, [baseline.diagnose(w) for w in Ws])
        stress[name] = {"windows": len(ys), "model": mm["accuracy"], "model_macro_f1": mm["macro_f1"],
                        "baseline": bm["accuracy"], "baseline_macro_f1": bm["macro_f1"],
                        "below_threshold": sum(r[0][1] < MIN_CONFIDENCE for r in ranks),
                        "model_confusion": mm["confusion"], "baseline_confusion": bm["confusion"]}
    out["classifier"]["stress_accuracy"] = stress
    say(f"      model accuracy {out['classifier']['model']['accuracy']:.3f}, "
        f"rule baseline {out['classifier']['rule_baseline']['accuracy']:.3f}")

    # 2. end to end on fault runs
    say(f"[2/5] end-to-end agent runs ({runs_per_fault} per fault, simulated reviewer)")
    e2e = []
    for fault in FAULTS:
        for k in range(runs_per_fault):
            e2e.append(run_episode(test_seed(fault, k), fault, model))
    _write_csv(RESULTS_DIR / "end_to_end.csv", e2e)
    out["end_to_end"] = _summarise_e2e(e2e)
    say(f"      mitigation success {out['end_to_end']['recovered']}/{out['end_to_end']['fault_runs']}")

    say(f"      mild faults (outside the training range), {runs_per_fault} per fault")
    mild = []
    for fault in FAULTS:
        for k in range(runs_per_fault):
            mild.append(run_episode(test_seed(fault, k), fault, model, sev_range=MILD_SEVERITY[fault]))
    _write_csv(RESULTS_DIR / "end_to_end_mild.csv", mild)
    out["end_to_end_mild"] = _summarise_e2e(mild)

    # 3. healthy runs
    say(f"[3/5] healthy runs (false alarms and a false email report)")
    ok_rows = [healthy_episode(test_seed("healthy", k), model) for k in range(TEST_RUNS_PER_LABEL)]
    _write_csv(RESULTS_DIR / "healthy_runs.csv", ok_rows)
    out["healthy"] = {"runs": len(ok_rows), "false_alarms": sum(r["false_alarm"] for r in ok_rows),
                      "false_emails_closed": sum(r["email_outcome"] == "no_incident" for r in ok_rows),
                      "changes_made": sum(r["changes_made"] for r in ok_rows)}
    say(f"      false alarms {out['healthy']['false_alarms']}/{len(ok_rows)}")

    # 4. time comparison with a manual response
    say("[4/5] time comparison with a manual response (assumed profiles)")
    tc_rows = []
    for fault in FAULTS:
        for k in range(runs_per_fault):
            agent_row = next(r for r in e2e if r["fault"] == fault and r["seed"] == test_seed(fault, k))
            row = {"fault": fault, "seed": test_seed(fault, k), "agent_recovery_steps": agent_row.get("recovery_steps"),
                   "agent_failed_requests": agent_row.get("failed_requests")}
            for pname, p in MANUAL_PROFILES.items():
                delay = sum(p.values()) * 60 // STEP_SECONDS
                m = manual_episode(test_seed(fault, k), fault, delay)
                row[f"{pname}_recovery_steps"] = m["recovery_steps"]
                row[f"{pname}_failed_requests"] = m.get("failed_requests")
            tc_rows.append(row)
    _write_csv(RESULTS_DIR / "time_comparison.csv", tc_rows)
    out["time_comparison"] = _summarise_time(tc_rows)

    # 5. safeguards
    say("[5/5] controlled safeguard cases")
    sg = safeguards(model)
    _write_csv(RESULTS_DIR / "safeguards.csv", sg)
    out["safeguards"] = _summarise_safeguards(sg)

    (RESULTS_DIR / "summary.json").write_text(json.dumps(out, indent=2, default=str))
    (RESULTS_DIR / "summary.md").write_text(summary_markdown(out))
    say(f"\nwritten: {RESULTS_DIR / 'summary.md'}")
    return out


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0}
    a = np.array(vals, dtype=float)
    return {"n": len(vals), "mean": round(float(a.mean()), 1), "median": round(float(np.median(a)), 1),
            "max": int(a.max()), "min": int(a.min())}


def _summarise_e2e(rows):
    by = {}
    for f in FAULTS:
        rs = [r for r in rows if r["fault"] == f]
        by[f] = {"runs": len(rs), "detected": sum(r.get("detected", False) for r in rs),
                 "diagnosed_correctly": sum(r.get("predicted") == f for r in rs),
                 "baseline_correct": sum(r.get("baseline") == f for r in rs),
                 "resolved": sum(r.get("status") == "resolved" for r in rs),
                 "detection": _stats([r.get("detection_steps") for r in rs]),
                 "recovery": _stats([r.get("recovery_steps") for r in rs]),
                 "statuses": {s: sum(r.get("status") == s for r in rs) for s in set(r.get("status") for r in rs)}}
    unresolved = [{"seed": r["seed"], "fault": r["fault"], "status": r.get("status"),
                   "reason": r.get("reason", "monitoring rule never fired")}
                  for r in rows if r.get("status") != "resolved"]
    return {"fault_runs": len(rows), "detected": sum(r.get("detected", False) for r in rows),
            "recovered": sum(r.get("status") == "resolved" for r in rows),
            "healthy_after": sum(bool(r.get("healthy_after")) for r in rows),
            "diagnosis_accuracy": round(sum(r.get("predicted") == r["fault"] for r in rows)
                                        / max(1, sum(r.get("detected", False) for r in rows)), 4),
            "sent_to_reviewer": sum(r.get("reviewed", False) for r in rows),
            "handover": sum(r.get("status") == "handover" for r in rows),
            "not_detected": sum(r.get("status") == "not_detected" for r in rows),
            "wrong_fix_merged": sum(bool(r.get("wrong_fix_merged")) for r in rows),
            "detection": _stats([r.get("detection_steps") for r in rows]),
            "recovery": _stats([r.get("recovery_steps") for r in rows]),
            "by_fault": by, "unresolved": unresolved}


def _summarise_time(rows):
    out = {}
    for f in FAULTS + ["all"]:
        rs = rows if f == "all" else [r for r in rows if r["fault"] == f]
        entry = {"agent": _stats([r["agent_recovery_steps"] for r in rs]),
                 "agent_failed_requests": round(float(np.mean([r["agent_failed_requests"] or 0 for r in rs])))}
        for p in MANUAL_PROFILES:
            st = _stats([r[f"{p}_recovery_steps"] for r in rs])
            entry[p] = st
            entry[f"{p}_failed_requests"] = round(float(np.mean([r[f"{p}_failed_requests"] or 0 for r in rs])))
            if st.get("n") and entry["agent"].get("n"):
                entry[f"{p}_reduction_pct"] = round(100 * (1 - entry["agent"]["mean"] / st["mean"]), 1)
        out[f] = entry
    out["profiles_minutes"] = MANUAL_PROFILES
    return out


def _summarise_safeguards(rows):
    out = {}
    for r in rows:
        e = out.setdefault(r["case"], {"runs": 0, "statuses": {}, "examples": []})
        e["runs"] += 1
        e["statuses"][r["status"]] = e["statuses"].get(r["status"], 0) + 1
        if len(e["examples"]) < 2:
            e["examples"].append(r["reason"])
    return out


def _m(steps):
    return f"{steps * STEP_SECONDS / 60:.1f} min" if steps is not None else "-"


def summary_markdown(o: dict) -> str:
    c = o["classifier"]
    L = [f"# AutoSRE evaluation results", "",
         f"Generated {o['generated']}. One simulation step = {o['step_seconds']} s (assumption). "
         f"All numbers come from `python -m autosre evaluate`.", "",
         "## 1. Diagnosis accuracy (held-out test windows, 20 per label)", "",
         "| method | accuracy | macro F1 |", "|---|---|---|",
         f"| NumPy logistic regression | {c['model']['accuracy']:.3f} | {c['model']['macro_f1']:.3f} |",
         f"| rule baseline | {c['rule_baseline']['accuracy']:.3f} | {c['rule_baseline']['macro_f1']:.3f} |",
         "", "| class | precision | recall | F1 | baseline F1 |", "|---|---|---|---|---|"]
    for lab in LABELS:
        p, b = c["model"]["per_class"][lab], c["rule_baseline"]["per_class"][lab]
        L.append(f"| {lab} | {p['precision']:.3f} | {p['recall']:.3f} | {p['f1']:.3f} | {b['f1']:.3f} |")
    L += ["", "Confusion matrix of the model (rows = true, columns = predicted, order "
          + ", ".join(LABELS) + "):", "", "```"] + [str(r) for r in c["model"]["confusion"]] + ["```", "",
          "### Harder conditions (same test seeds)", "",
          "| condition | windows | model acc | model F1 | baseline acc | baseline F1 | model below 0.70 |",
          "|---|---|---|---|---|---|---|"]
    for k, v in c["stress_accuracy"].items():
        L.append(f"| {k} | {v['windows']} | {v['model']:.3f} | {v['model_macro_f1']:.3f} | {v['baseline']:.3f} | "
                 f"{v['baseline_macro_f1']:.3f} | {v['below_threshold']} |")
    L += [""]
    e = o["end_to_end"]
    L += ["## 2. End-to-end runs (simulated reviewer for the cleanup approval)", "",
          f"- Fault runs attempted: {e['fault_runs']}, detected: {e['detected']}",
          f"- Diagnosis accuracy inside the loop: {e['diagnosis_accuracy']:.3f}",
          f"- Mitigation success (verified recovery): {e['recovered']}/{e['fault_runs']}",
          f"- Pull requests sent to the reviewer: {e['sent_to_reviewer']}; wrong fix merged: {e['wrong_fix_merged']}",
          f"- Detection duration: mean {e['detection'].get('mean')} steps, max {e['detection'].get('max')} steps",
          f"- Recovery duration: mean {e['recovery'].get('mean')} steps "
          f"({_m(e['recovery'].get('mean'))}), max {e['recovery'].get('max')} steps", "",
          "| fault | runs | diagnosed | resolved | detection mean/max | recovery mean/max |", "|---|---|---|---|---|---|"]
    for f, b in e["by_fault"].items():
        L.append(f"| {f} | {b['runs']} | {b['diagnosed_correctly']} | {b['resolved']} | "
                 f"{b['detection'].get('mean')}/{b['detection'].get('max')} | "
                 f"{b['recovery'].get('mean')}/{b['recovery'].get('max')} |")
    L += ["", "Unresolved runs: " + ("none" if not e["unresolved"] else
          "; ".join(f"{u['fault']} seed {u['seed']} ({u['status']}: {u['reason']})" for u in e["unresolved"])), ""]
    m = o["end_to_end_mild"]
    L += ["### Mild faults (outside the training range)", "",
          f"- Fault runs: {m['fault_runs']}, detected by the monitor: {m['detected']}",
          f"- Resolved: {m['recovered']}, handed over to an engineer: {m['handover']}, "
          f"wrong fix merged: {m['wrong_fix_merged']}", "",
          "| fault | runs | detected | resolved | outcomes |", "|---|---|---|---|---|"]
    for f, b in m["by_fault"].items():
        L.append(f"| {f} | {b['runs']} | {b['detected']} | {b['resolved']} | " +
                 ", ".join(f"{k}: {v}" for k, v in sorted(b["statuses"].items(), key=lambda kv: str(kv[0]))) + " |")
    L += [""]
    h = o["healthy"]
    L += ["## 3. Healthy runs", "",
          f"- Healthy runs watched for 120 steps: {h['runs']}; false alarms: {h['false_alarms']}",
          f"- False customer emails closed as no incident: {h['false_emails_closed']}/{h['runs']}",
          f"- Changes made on healthy systems: {h['changes_made']}", ""]
    t = o["time_comparison"]
    L += ["## 4. Recovery time against a manual response", "",
          "Manual profiles are assumptions (minutes): " +
          "; ".join(f"{k}: ack {v['acknowledge']} + investigate {v['investigate']} + change {v['change_and_deploy']}"
                    for k, v in t["profiles_minutes"].items()), "",
          "| fault | AutoSRE | " + " | ".join(MANUAL_PROFILES) + " |",
          "|---|---|" + "---|" * len(MANUAL_PROFILES)]
    for f in FAULTS + ["all"]:
        x = t[f]
        cells = [f"{_m(x[p].get('mean'))} (-{x.get(p + '_reduction_pct', '-')}%)" for p in MANUAL_PROFILES]
        L.append(f"| {f} | {_m(x['agent'].get('mean'))} | " + " | ".join(cells) + " |")
    L += ["", "Mean failed user requests from fault start to recovery:", "",
          "| fault | AutoSRE | " + " | ".join(MANUAL_PROFILES) + " |", "|---|---|" + "---|" * len(MANUAL_PROFILES)]
    for f in FAULTS + ["all"]:
        x = t[f]
        L.append(f"| {f} | {x['agent_failed_requests']} | " +
                 " | ".join(str(x[p + '_failed_requests']) for p in MANUAL_PROFILES) + " |")
    L += ["", "## 5. Controlled safeguard cases (5 seeds each)", "", "| case | outcomes | example reason |", "|---|---|---|"]
    for case, s in o["safeguards"].items():
        L.append(f"| {case} | " + ", ".join(f"{k}: {v}" for k, v in s["statuses"].items()) +
                 f" | {s['examples'][0]} |")
    return "\n".join(L) + "\n"
