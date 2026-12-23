import numpy as np
import pytest

from autosre import baseline, mail, monitor
from autosre.agent import Agent, Incident, RejectingReviewer, SimulatedReviewer
from autosre.config import FAULTS, LABELS
from autosre.dataset import generate, load_split, simulate_run
from autosre.features import FEATURE_NAMES, vector
from autosre.harness import Harness, PolicyViolation
from autosre.lab import Lab
from autosre.model import SoftmaxClassifier, metrics
from autosre.playbooks import PlanError, make_plan
from autosre.simulator import Cluster
from autosre.validation import run_checks


@pytest.fixture(scope="session")
def model(tmp_path_factory):
    db = tmp_path_factory.mktemp("data") / "t.db"
    generate(db, train_per_label=15, test_per_label=5, verbose=False)
    X, y = load_split("train", db)
    return SoftmaxClassifier(epochs=1500).fit(X, y)


def _lab(tmp_path, fault=None, seed=3, severity=None):
    lab = Lab.create(tmp_path / "lab", seed=seed)
    if fault:
        lab.inject(fault, severity)
        assert monitor.watch(lab.cluster, 150) is not None
    return lab


def _request(lab, text="From: a@b.c\nSubject: errors\n\ncheckout errors"):
    return mail.to_request(mail.parse_email(text), lab.next_incident_id(), lab.cluster.t)


# ------------------------------------------------------------------ simulator
def test_simulator_is_deterministic():
    a, b = Cluster(seed=5), Cluster(seed=5)
    assert a.run(30) == b.run(30)


def test_healthy_system_raises_no_alert():
    c = Cluster(seed=11)
    assert monitor.watch(c, 200) is None


@pytest.mark.parametrize("fault,rule", [("missing_config", "OrdersHighErrorRate"),
                                        ("traffic_overload", "Gateway"),
                                        ("disk_full", "DatabaseDiskAlmostFull")])
def test_each_fault_triggers_its_alert(fault, rule):
    meta, _, _ = simulate_run(123, fault)
    assert meta["alert_step"] is not None and meta["alert_rule"].startswith(rule)


def test_state_round_trip(tmp_path):
    c = Cluster(seed=2)
    c.run(10)
    c.save(tmp_path / "p.json")
    d = Cluster.load(tmp_path / "p.json")
    assert c.step() == d.step()


# ------------------------------------------------------------------ data + model
def test_features_have_fixed_length():
    _, _, w = simulate_run(1, "disk_full")
    assert vector(w).shape == (len(FEATURE_NAMES),)


def test_train_and_test_seeds_do_not_overlap(tmp_path):
    import sqlite3
    db = tmp_path / "d.db"
    generate(db, train_per_label=3, test_per_label=2, verbose=False)
    con = sqlite3.connect(db)
    tr = {r[0] for r in con.execute("SELECT seed FROM runs WHERE split='train'")}
    te = {r[0] for r in con.execute("SELECT seed FROM runs WHERE split='test'")}
    assert tr and te and not tr & te


def test_classifier_learns(model):
    X, y = [], []
    for label in LABELS:
        for k in range(5):
            _, _, w = simulate_run(777_000 + k + 10 * LABELS.index(label), label)
            X.append(vector(w)); y.append(label)
    assert metrics(y, model.predict(np.array(X)))["accuracy"] >= 0.9


def test_model_save_load(model, tmp_path):
    model.save(tmp_path / "m.json")
    m2 = SoftmaxClassifier.load(tmp_path / "m.json")
    _, _, w = simulate_run(4, "traffic_overload")
    assert m2.rank(w)[0][0] == model.rank(w)[0][0]


def test_rule_baseline_on_clear_cases():
    for fault in FAULTS:
        _, _, w = simulate_run(42, fault)
        assert baseline.diagnose(w) == fault


# ------------------------------------------------------------------ email intake
def test_email_parsing_full_message():
    text = ("From: Sara <sara@x.example>\nTo: oncall@lab.local\nSubject: URGENT checkout failing\n\n"
            "Customers get an error on the orders page.")
    req = mail.to_request(mail.parse_email(text), "INC-1", 0)
    assert req.source == "email" and req.service_hint == "orders"
    assert "errors" in req.symptoms and req.priority == "high"


def test_email_parsing_plain_paste():
    req = mail.to_request(mail.parse_email("website very slow, pages time out"), "INC-2", 0)
    assert req.service_hint == "gateway" and "slow" in req.symptoms


def test_alert_email_round_trip():
    c = Cluster(seed=1)
    c.inject("disk_full", 1.0)
    alert = monitor.watch(c, 150)
    req = mail.to_request(mail.parse_email(mail.alert_email(alert, c)), "INC-3", c.t)
    assert req.source == "alert" and req.alert_rule == "DatabaseDiskAlmostFull"
    assert req.service_hint == "database" and req.symptoms == ["disk"]


# ------------------------------------------------------------------ planner + validation
def test_restore_config_uses_git_history(tmp_path):
    lab = _lab(tmp_path, "missing_config", severity=0.9)
    plan = make_plan("missing_config", lab.repo, lab.cluster.window(6), "INC-9")
    assert plan.files["configs/orders.json"]["db_url"].startswith("postgres://")


def test_precondition_blocks_wrong_playbook(tmp_path):
    lab = _lab(tmp_path)
    lab.cluster.run(6)
    with pytest.raises(PlanError):
        make_plan("traffic_overload", lab.repo, lab.cluster.window(6), "INC-9")


def test_validation_rejects_replicas_over_limit(tmp_path):
    lab = _lab(tmp_path, "traffic_overload", severity=3.0)
    plan = make_plan("traffic_overload", lab.repo, lab.cluster.window(6), "INC-9")
    plan.files["configs/gateway.json"]["replicas"] = 12
    lab.repo.checkout("bad", create=True)
    lab.repo.write_file("configs/gateway.json", plan.files["configs/gateway.json"])
    lab.repo.commit("bad change")
    checks = {c["name"]: c["passed"] for c in run_checks(lab.repo, "bad", plan)}
    assert checks["replica_limits"] is False


def test_validation_rejects_out_of_scope_file(tmp_path):
    lab = _lab(tmp_path, "traffic_overload", severity=3.0)
    plan = make_plan("traffic_overload", lab.repo, lab.cluster.window(6), "INC-9")
    lab.repo.checkout("scope", create=True)
    lab.repo.write_file("configs/gateway.json", plan.files["configs/gateway.json"])
    cfg = lab.repo.configs_at("main")["database"]; cfg["log_retention_days"] = 1
    lab.repo.write_file("configs/database.json", cfg)
    lab.repo.commit("too much")
    checks = {c["name"]: c["passed"] for c in run_checks(lab.repo, "scope", plan)}
    assert checks["change_scope"] is False


# ------------------------------------------------------------------ harness
def test_harness_refuses_merge_without_gates(tmp_path, model):
    lab = _lab(tmp_path)
    agent = Agent(lab, model, write_files=False, echo=False)
    H = Harness(clock=lambda: lab.cluster.t, echo=False)
    agent._register_tools(H, Incident(request=_request(lab)))
    with pytest.raises(PolicyViolation):
        H.call("merge_pull_request")
    assert H.trace[-1]["allowed"] is False


def test_harness_observation_budget(tmp_path, model):
    lab = _lab(tmp_path)
    agent = Agent(lab, model, write_files=False, echo=False)
    H = Harness(clock=lambda: lab.cluster.t, echo=False)
    agent._register_tools(H, Incident(request=_request(lab)))
    H.call("collect_window"); H.call("collect_window")
    with pytest.raises(PolicyViolation):
        H.call("collect_window")


# ------------------------------------------------------------------ end to end
@pytest.mark.parametrize("fault", FAULTS)
def test_agent_resolves_each_fault(tmp_path, model, fault):
    lab = _lab(tmp_path, fault)
    inc = Agent(lab, model, reviewer=SimulatedReviewer(), echo=False).handle(_request(lab))
    assert inc.status == "resolved", inc.reason
    assert inc.label == fault and inc.pr.status == "merged"
    assert (lab.reports / f"{inc.request.id}.md").exists()
    assert monitor.healthy(lab.cluster.run(6) and lab.cluster.history)


def test_false_report_is_closed(tmp_path, model):
    lab = _lab(tmp_path)
    inc = Agent(lab, model, echo=False).handle(_request(lab))
    assert inc.status == "no_incident" and inc.pr is None


def test_reviewer_rejection_stops_cleanup(tmp_path, model):
    lab = _lab(tmp_path, "disk_full")
    inc = Agent(lab, model, reviewer=RejectingReviewer(), echo=False).handle(_request(lab))
    assert inc.status == "handover" and inc.pr.status == "closed"
    assert lab.repo.operations_at("main") == {}


def test_failed_verification_reverts(tmp_path, model):
    lab = _lab(tmp_path, "traffic_overload", severity=2.5)
    hooks = {"after_apply": lambda l: setattr(l.cluster, "surge", 2.6)}
    inc = Agent(lab, model, hooks=hooks, echo=False).handle(_request(lab))
    assert inc.status == "rolled_back" and inc.pr.status == "reverted"
    assert lab.repo.configs_at("main")["gateway"]["replicas"] == 2


def test_all_sample_email_scenarios_behave_as_expected():
    from autosre.model import SoftmaxClassifier
    from autosre.config import MODEL_PATH
    from autosre.scenarios import SCENARIOS, run_one
    model = SoftmaxClassifier.load(MODEL_PATH)
    for n, fault, mail_file, dec, exp, _ in SCENARIOS:
        assert run_one(fault, mail_file, dec, model)["status"] == exp, f"scenario {n}"
