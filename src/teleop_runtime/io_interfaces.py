from __future__ import annotations
from dataclasses import dataclass
from abc import ABC, abstractmethod
import time
import numpy as np


@dataclass
class OperatorState:
    timestamp: float
    position: np.ndarray
    orientation: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    handedness: int


class OperatorStateStream(ABC):
    @abstractmethod
    def read(self) -> OperatorState:
        raise NotImplementedError


class RobotCommandSink(ABC):
    @abstractmethod
    def send_velocity(self, linear: np.ndarray, angular: np.ndarray) -> None:
        raise NotImplementedError


class SessionLogger:
    def __init__(self):
        self.rows = []

    def push(self, item: dict) -> None:
        item = dict(item)
        item["wall_time"] = time.time()
        self.rows.append(item)
