from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class DMPConfig:
    n_basis: int = 20
    alpha_s: float = 4.0


class DMP:
    def __init__(self, config: DMPConfig):
        self.config = config
        self.centers = np.exp(-self.config.alpha_s * np.linspace(0, 1, self.config.n_basis))
        widths = np.diff(np.r_[self.centers, self.centers[-1] * 0.5])
        self.widths = 1.0 / (np.square(widths) + 1e-6)

    def phase(self, n_steps: int) -> np.ndarray:
        t = np.linspace(0, 1, n_steps)
        return np.exp(-self.config.alpha_s * t)

    def basis(self, s: np.ndarray) -> np.ndarray:
        psi = np.exp(-self.widths[None, :] * np.square(s[:, None] - self.centers[None, :]))
        denom = np.sum(psi, axis=1, keepdims=True) + 1e-8
        return psi / denom

    def fit(self, y: np.ndarray) -> np.ndarray:
        if y.ndim == 1:
            y = y[:, None]
        n_steps, dim = y.shape
        s = self.phase(n_steps)
        phi = self.basis(s)
        y0 = y[0]
        g = y[-1]
        linear = y0[None, :] + (g - y0)[None, :] * (1.0 - s[:, None])
        residual = y - linear
        w, *_ = np.linalg.lstsq(phi, residual, rcond=None)
        return np.concatenate([y0, g, w.reshape(-1)], axis=0)

    def rollout(self, theta: np.ndarray, n_steps: int, dim: int) -> np.ndarray:
        y0 = theta[:dim]
        g = theta[dim : 2 * dim]
        w = theta[2 * dim :].reshape(self.config.n_basis, dim)
        s = self.phase(n_steps)
        phi = self.basis(s)
        linear = y0[None, :] + (g - y0)[None, :] * (1.0 - s[:, None])
        return linear + phi @ w

    def theta_dim(self, dim: int) -> int:
        return dim * 2 + self.config.n_basis * dim
