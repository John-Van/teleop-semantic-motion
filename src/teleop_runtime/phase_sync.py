from __future__ import annotations
import numpy as np


class ProgressPhaseSynchronizer:
    def __init__(self, mode: str = "exp", alpha_s: float = 4.0):
        self.mode = mode
        self.alpha_s = alpha_s

    def progress(self, x_human: np.ndarray, x0: np.ndarray, xg: np.ndarray) -> float:
        denom = np.linalg.norm(xg - x0) + 1e-8
        raw = np.linalg.norm(x_human - x0) / denom
        return float(np.clip(raw, 0.0, 1.0))

    def phase(self, progress: float) -> float:
        progress = float(np.clip(progress, 0.0, 1.0))
        if self.mode == "linear":
            return 1.0 - progress
        return float(np.exp(-self.alpha_s * progress))
