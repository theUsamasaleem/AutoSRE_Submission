"""Multinomial logistic regression written in NumPy, plus metrics helpers."""
from __future__ import annotations

import json
from typing import Dict, List, Sequence

import numpy as np

from .config import LABELS
from .features import FEATURE_NAMES, vector


class SoftmaxClassifier:
    def __init__(self, labels: Sequence[str] = LABELS, l2: float = 1e-3,
                 lr: float = 0.5, epochs: int = 3000) -> None:
        self.labels = list(labels)
        self.l2, self.lr, self.epochs = l2, lr, epochs
        self.mean = self.std = self.W = self.b = None
        self.loss_curve: List[float] = []

    # normalisation is fitted on training data only
    def _norm(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: Sequence[str]) -> "SoftmaxClassifier":
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        Xn = self._norm(X)
        idx = np.array([self.labels.index(v) for v in y])
        Y = np.eye(len(self.labels))[idx]
        n, d = Xn.shape
        rng = np.random.default_rng(0)
        self.W = rng.normal(0, 0.01, (d, len(self.labels)))
        self.b = np.zeros(len(self.labels))
        self.loss_curve = []
        for epoch in range(self.epochs):
            P = self._softmax(Xn @ self.W + self.b)
            grad = (P - Y) / n
            self.W -= self.lr * (Xn.T @ grad + self.l2 * self.W)
            self.b -= self.lr * grad.sum(axis=0)
            if epoch % 50 == 0 or epoch == self.epochs - 1:
                loss = -np.mean(np.sum(Y * np.log(P + 1e-12), axis=1)) + 0.5 * self.l2 * np.sum(self.W ** 2)
                self.loss_curve.append(float(loss))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._softmax(self._norm(np.atleast_2d(X)) @ self.W + self.b)

    def predict(self, X: np.ndarray) -> List[str]:
        return [self.labels[i] for i in self.predict_proba(X).argmax(axis=1)]

    def rank(self, window: List[dict]) -> List[tuple]:
        p = self.predict_proba(vector(window))[0]
        order = np.argsort(-p)
        return [(self.labels[i], float(p[i])) for i in order]

    def top_features(self, window: List[dict], label: str, k: int = 4) -> List[tuple]:
        """Features that pushed the score of `label` up the most (weight x normalised value)."""
        x = self._norm(vector(window))
        contrib = x * self.W[:, self.labels.index(label)]
        order = np.argsort(-contrib)[:k]
        return [(FEATURE_NAMES[i], float(contrib[i])) for i in order]

    # ------------------------------------------------------------ save/load
    def save(self, path, extra: Dict = None) -> None:
        data = {"type": "multinomial_logistic_regression", "labels": self.labels,
                "features": FEATURE_NAMES, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "W": self.W.tolist(), "b": self.b.tolist(),
                "hyperparameters": {"l2": self.l2, "lr": self.lr, "epochs": self.epochs},
                "loss_curve": self.loss_curve}
        data.update(extra or {})
        with open(path, "w") as fh:
            json.dump(data, fh, indent=1)

    @classmethod
    def load(cls, path) -> "SoftmaxClassifier":
        with open(path) as fh:
            d = json.load(fh)
        if d["features"] != FEATURE_NAMES:
            raise ValueError("model was trained on a different feature set; run `python -m autosre train`")
        m = cls(d["labels"], **d["hyperparameters"])
        m.mean, m.std = np.array(d["mean"]), np.array(d["std"])
        m.W, m.b = np.array(d["W"]), np.array(d["b"])
        m.loss_curve = d.get("loss_curve", [])
        m.meta = d
        return m


def metrics(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = LABELS) -> dict:
    labels = list(labels)
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[labels.index(t), labels.index(p)] += 1
    per = {}
    for i, lab in enumerate(labels):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[lab] = {"precision": round(float(prec), 3), "recall": round(float(rec), 3),
                    "f1": round(float(f1), 3), "support": int(cm[i, :].sum())}
    acc = float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0
    macro = float(np.mean([per[l]["f1"] for l in labels]))
    return {"accuracy": round(acc, 4), "macro_f1": round(macro, 4), "per_class": per,
            "confusion": cm.tolist(), "labels": labels}
