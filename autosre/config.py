"""Shared constants, file locations and the known-good configuration.

Timing is counted in simulation steps. One step is treated as 10 seconds of
service time. That conversion is an assumption used only to make the numbers
easier to read; every result is also reported in steps.
"""
from __future__ import annotations

from pathlib import Path

STEP_SECONDS = 10

# Observation and delivery windows, in steps
WINDOW = 6            # one observation window (1 minute)
MAX_WINDOWS = 2       # first window plus one extra if the score is low
STAGING_STEPS = 6     # staging run on a copy of production
VERIFY_STEPS = 6      # verification window after the change is applied
PR_STEPS = 1          # branch, commit and pull request record
REVIEW_STEPS = 12     # assumed reviewer response time (2 minutes)

MIN_CONFIDENCE = 0.70

LABELS = ["healthy", "missing_config", "traffic_overload", "disk_full"]
FAULTS = LABELS[1:]
COMPONENTS = ["gateway", "orders", "database"]
FAULT_COMPONENT = {
    "missing_config": "orders",
    "traffic_overload": "gateway",
    "disk_full": "database",
}

# Severity range per fault (sampled uniformly)
#   missing_config:   share of orders pods running the broken config
#   traffic_overload: multiplier on normal traffic
#   disk_full:        disk growth in percentage points per step
SEVERITY = {
    "missing_config": (0.5, 1.0),
    "traffic_overload": (2.2, 3.5),
    "disk_full": (0.4, 1.2),
    "memory_leak": (0.6, 1.0),     # not a trained class, used for the handover case
}

GOOD_CONFIG = {
    "gateway": {
        "service": "gateway",
        "version": "2.3.0",
        "replicas": 2,
        "max_replicas": 6,
        "capacity_per_replica_rps": 90,
        "timeout_ms": 2000,
    },
    "orders": {
        "service": "orders",
        "version": "1.4.2",
        "replicas": 2,
        "db_url": "postgres://database:5432/orders",
        "cache_ttl_s": 30,
    },
    "database": {
        "service": "database",
        "version": "14.9",
        "disk_gb": 100,
        "log_retention_days": 7,
    },
}

REQUIRED_FIELDS = {
    "gateway": ["service", "version", "replicas", "max_replicas", "capacity_per_replica_rps"],
    "orders": ["service", "version", "replicas", "db_url"],
    "database": ["service", "version", "disk_gb", "log_retention_days"],
}
HARD_REPLICA_LIMIT = 6

# Dataset sizes from the proposal
TRAIN_RUNS_PER_LABEL = 50
TEST_RUNS_PER_LABEL = 20
TRAIN_SEED_BASE = 10_000
TEST_SEED_BASE = 90_000

# Paths (all relative to the deliverables folder)
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "autosre.db"
MODEL_PATH = ROOT / "models" / "classifier.json"
RESULTS_DIR = ROOT / "results"
LAB_DIR = ROOT / "lab"
SAMPLES_DIR = ROOT / "samples"
