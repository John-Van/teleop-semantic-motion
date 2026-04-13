from __future__ import annotations
import numpy as np


def rigid_transform(a: np.ndarray, b: np.ndarray):
    a_mean = a.mean(axis=0)
    b_mean = b.mean(axis=0)
    aa = a - a_mean
    bb = b - b_mean
    h = aa.T @ bb
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    t = b_mean - r @ a_mean
    return r, t
