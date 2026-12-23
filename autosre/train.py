"""Offline training: load the training split from SQLite, fit, save the model."""
from __future__ import annotations

import json
from datetime import datetime

from . import baseline
from .config import DB_PATH, MODEL_PATH, RESULTS_DIR
from .dataset import load_split
from .model import SoftmaxClassifier, metrics


def train(verbose: bool = True) -> dict:
    X, y = load_split("train", DB_PATH)
    Xt, yt = load_split("test", DB_PATH)
    model = SoftmaxClassifier().fit(X, y)
    train_m = metrics(y, model.predict(X))
    test_m = metrics(yt, model.predict(Xt))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    info = {"version": "classifier-v1", "trained_at": datetime.now().isoformat(timespec="seconds"),
            "train_rows": len(y), "test_rows": len(yt),
            "train_accuracy": train_m["accuracy"], "test_accuracy": test_m["accuracy"]}
    model.save(MODEL_PATH, extra=info)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "training.json").write_text(json.dumps({**info, "loss_curve": model.loss_curve,
                                                           "train": train_m, "test": test_m}, indent=2))
    if verbose:
        print(f"  trained on {len(y)} windows, {X.shape[1]} features, {len(model.labels)} classes")
        print(f"  final training loss {model.loss_curve[-1]:.4f}")
        print(f"  accuracy: train {train_m['accuracy']:.3f}, held-out test {test_m['accuracy']:.3f}")
        print(f"  saved {MODEL_PATH}")
    return info
