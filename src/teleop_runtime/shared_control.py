from __future__ import annotations
import numpy as np


class AdaptiveSharedController:
    def __init__(self, alpha_base_transit: float, alpha_base_precision: float, consistency_scale: float):
        self.alpha_base_transit = alpha_base_transit
        self.alpha_base_precision = alpha_base_precision
        self.consistency_scale = consistency_scale
        self.alpha_prev = 0.0

    def base_weight(self, meta_motion: int) -> float:
        if meta_motion in {3, 4, 5, 6}:
            return self.alpha_base_precision
        return self.alpha_base_transit

    def consistency(self, x_human: np.ndarray, x_ref: np.ndarray) -> float:
        d = np.linalg.norm(x_human - x_ref)
        return float(np.exp(-self.consistency_scale * d))

    def blend(
        self,
        u_human_linear: np.ndarray,
        u_human_angular: np.ndarray,
        u_ref_linear: np.ndarray,
        u_ref_angular: np.ndarray,
        meta_motion: int,
        confidence: float,
        x_human: np.ndarray,
        x_ref: np.ndarray,
        lp: float = 0.2,
    ):
        alpha_raw = self.base_weight(meta_motion) * float(confidence) * self.consistency(x_human, x_ref)
        alpha = (1.0 - lp) * self.alpha_prev + lp * alpha_raw
        self.alpha_prev = alpha
        linear = alpha * u_ref_linear + (1.0 - alpha) * u_human_linear
        angular = alpha * u_ref_angular + (1.0 - alpha) * u_human_angular
        return linear, angular, float(alpha)
