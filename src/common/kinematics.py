from __future__ import annotations
import numpy as np


def finite_difference(x: np.ndarray, dt: float) -> np.ndarray:
    return np.gradient(x, dt, axis=0)


def ensure_orientation_3d(orientation: np.ndarray) -> np.ndarray:
    if orientation.shape[-1] == 3:
        return orientation
    if orientation.shape[-1] == 4:
        qw, qx, qy, qz = orientation.T
        roll = np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
        pitch = np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1.0, 1.0))
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return np.stack([roll, pitch, yaw], axis=-1)
    raise ValueError("orientation must be Euler angles or quaternions")


def build_feature_matrix(stream: dict) -> np.ndarray:
    position = stream["position"]
    orientation = ensure_orientation_3d(stream["orientation"])
    linear_velocity = stream.get("linear_velocity")
    angular_velocity = stream.get("angular_velocity")
    linear_acceleration = stream.get("linear_acceleration")
    angular_acceleration = stream.get("angular_acceleration")
    if linear_velocity is None:
        linear_velocity = np.gradient(position, axis=0)
    if angular_velocity is None:
        angular_velocity = np.gradient(orientation, axis=0)
    if linear_acceleration is None:
        linear_acceleration = np.gradient(linear_velocity, axis=0)
    if angular_acceleration is None:
        angular_acceleration = np.gradient(angular_velocity, axis=0)
    return np.concatenate(
        [
            position,
            orientation,
            linear_velocity,
            angular_velocity,
            linear_acceleration,
            angular_acceleration,
        ],
        axis=-1,
    ).astype(np.float32)
