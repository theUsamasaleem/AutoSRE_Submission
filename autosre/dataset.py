"""Generate the labelled dataset from the simulator and store it in SQLite.

Where the data comes from: every row is produced by `simulator.Cluster`. One
*run* starts a fresh system with its own seed, lets it run normally for a
while, injects at most one fault, waits for the monitoring rule to fire and
then records the observation window that the agent would see. Healthy runs
have no fault and give the fourth label.

Training and test runs use separate seed ranges, so no test run shares a
random stream with a training run.

Database tables (data/autosre.db):
  runs      one row per run: split, seed, label, severity, injection and alert step
  metrics   one row per run, step and component (the raw time series)
  logs      every log line written during the run
  features  the 16 features of the observation window, plus the label
"""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import monitor
from .config import (DATA_DIR, DB_PATH, LABELS, SEVERITY, TEST_RUNS_PER_LABEL, TEST_SEED_BASE,
                     TRAIN_RUNS_PER_LABEL, TRAIN_SEED_BASE, WINDOW)
from .features import FEATURE_NAMES, extract
from .simulator import Cluster

MAX_WAIT = 150   # steps after injection before a run is marked "no alert"


def simulate_run(seed: int, label: str, noise: Optional[float] = None, log_loss: float = 0.0,
                 severity_range: Optional[Tuple[float, float]] = None) -> Tuple[dict, List[dict], List[dict]]:
    """Return (run metadata, full history, observation window)."""
    meta_rng = np.random.default_rng(seed + 7_777)
    noise = float(meta_rng.uniform(0.8, 1.2)) if noise is None else noise
    c = Cluster(seed=seed, noise=noise, log_loss=log_loss)
    warm = int(meta_rng.integers(15, 30))
    c.run(warm)
    meta = {"seed": seed, "label": label, "noise": round(noise, 3), "severity": None,
            "inject_step": None, "alert_step": None, "alert_rule": None}
    if label == "healthy":
        c.run(int(meta_rng.integers(0, 30)))
        start = c.t
        c.run(WINDOW)
    else:
        lo, hi = severity_range or SEVERITY[label]
        sev = float(meta_rng.uniform(lo, hi))
        c.inject(label, sev)
        meta.update(severity=round(sev, 3), inject_step=c.t)
        alert = monitor.watch(c, MAX_WAIT)
        if alert:
            meta.update(alert_step=alert.t, alert_rule=alert.rule)
        start = c.t
        c.run(WINDOW)
    window = [s for s in c.history if s["t"] >= start]
    meta["window_start"] = start
    return meta, list(c.history), window


SCHEMA = """
CREATE TABLE runs (run_id INTEGER PRIMARY KEY, split TEXT, seed INTEGER, label TEXT,
    severity REAL, noise REAL, inject_step INTEGER, alert_step INTEGER, alert_rule TEXT,
    window_start INTEGER);
CREATE TABLE metrics (run_id INTEGER, step INTEGER, component TEXT, rps REAL, error_rate REAL,
    latency_ms REAL, cpu_pct REAL, disk_pct REAL, restarts INTEGER, replicas INTEGER);
CREATE TABLE logs (run_id INTEGER, step INTEGER, component TEXT, level TEXT, message TEXT);
CREATE TABLE features (run_id INTEGER PRIMARY KEY, split TEXT, label TEXT, {cols});
CREATE INDEX idx_metrics_run ON metrics(run_id);
CREATE INDEX idx_logs_run ON logs(run_id);
""".format(cols=", ".join(f"{c} REAL" for c in FEATURE_NAMES))


def generate(db_path: Path = DB_PATH, train_per_label: int = TRAIN_RUNS_PER_LABEL,
             test_per_label: int = TEST_RUNS_PER_LABEL, verbose: bool = True) -> Dict[str, int]:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    run_id = 0
    counts = {}
    plan = [("train", TRAIN_SEED_BASE, train_per_label), ("test", TEST_SEED_BASE, test_per_label)]
    for split, base, n in plan:
        for li, label in enumerate(LABELS):
            for k in range(n):
                seed = base + li * 1000 + k
                meta, history, window = simulate_run(seed, label)
                run_id += 1
                con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (run_id, split, seed, label, meta["severity"], meta["noise"],
                             meta["inject_step"], meta["alert_step"], meta["alert_rule"],
                             meta["window_start"]))
                rows, lrows = [], []
                for s in history:
                    for comp, v in s["metrics"].items():
                        rows.append((run_id, s["t"], comp, v.get("rps"), v.get("error_rate"),
                                     v.get("latency_ms"), v.get("cpu_pct"), v.get("disk_pct"),
                                     v.get("restarts"), v.get("replicas")))
                    for line in s["logs"]:
                        lrows.append((run_id, s["t"], line["component"], line["level"], line["message"]))
                con.executemany("INSERT INTO metrics VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
                con.executemany("INSERT INTO logs VALUES (?,?,?,?,?)", lrows)
                f = extract(window)
                con.execute(f"INSERT INTO features VALUES (?,?,?,{','.join('?' * len(FEATURE_NAMES))})",
                            (run_id, split, label, *[f[c] for c in FEATURE_NAMES]))
                counts[f"{split}/{label}"] = counts.get(f"{split}/{label}", 0) + 1
        if verbose:
            print(f"  {split}: {n} runs x {len(LABELS)} labels")
    con.commit()
    export_csv(con, db_path.parent)
    con.close()
    return counts


def export_csv(con: sqlite3.Connection, out_dir: Path = DATA_DIR) -> None:
    for split in ("train", "test"):
        cur = con.execute(f"SELECT run_id, label, {', '.join(FEATURE_NAMES)} FROM features "
                          f"WHERE split=? ORDER BY run_id", (split,))
        with open(out_dir / f"{split}_features.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["run_id", "label", *FEATURE_NAMES])
            for row in cur:
                w.writerow([row[0], row[1], *[round(x, 5) for x in row[2:]]])
    cur = con.execute("SELECT * FROM runs ORDER BY run_id")
    with open(out_dir / "runs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([d[0] for d in cur.description])
        w.writerows(cur)


def load_split(split: str, db_path: Path = DB_PATH) -> Tuple[np.ndarray, List[str]]:
    if not Path(db_path).exists():
        raise FileNotFoundError(f"{db_path} not found; run `python -m autosre generate` first")
    con = sqlite3.connect(db_path)
    rows = con.execute(f"SELECT label, {', '.join(FEATURE_NAMES)} FROM features WHERE split=? "
                       f"ORDER BY run_id", (split,)).fetchall()
    con.close()
    return np.array([r[1:] for r in rows], dtype=float), [r[0] for r in rows]


def summary(db_path: Path = DB_PATH) -> str:
    con = sqlite3.connect(db_path)
    out = ["split   label              runs  mean alert delay (steps)"]
    for split, label, n, delay in con.execute(
            "SELECT split, label, COUNT(*), AVG(alert_step - inject_step) FROM runs "
            "GROUP BY split, label ORDER BY split DESC, label"):
        d = f"{delay:.1f}" if delay is not None else "-"
        out.append(f"{split:<7} {label:<18} {n:>4}  {d}")
    for table in ("runs", "metrics", "logs", "features"):
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        out.append(f"table {table:<9} {n:>7} rows")
    con.close()
    return "\n".join(out)
