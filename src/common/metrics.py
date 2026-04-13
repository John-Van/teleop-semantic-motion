from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def frame_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def boundary_f1(y_true, y_pred) -> float:
    def boundaries(seq):
        out = set()
        for i in range(1, len(seq)):
            if seq[i] != seq[i - 1]:
                out.add(i)
        return out

    b_true = boundaries(y_true)
    b_pred = boundaries(y_pred)
    if not b_true and not b_pred:
        return 1.0
    if not b_true or not b_pred:
        return 0.0
    tp = len(b_true & b_pred)
    p = tp / max(len(b_pred), 1)
    r = tp / max(len(b_true), 1)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def confusion(y_true, y_pred, n_classes: int):
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def normalized_mse(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.mean(np.square(b)) + 1e-8
    return float(np.mean(np.square(a - b)) / denom)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def jerk_score(x: np.ndarray, dt: float) -> float:
    jerk = np.gradient(np.gradient(np.gradient(x, dt, axis=0), dt, axis=0), dt, axis=0)
    return float(np.mean(np.square(jerk)))
