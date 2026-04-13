from __future__ import annotations
import numpy as np
from src.teleop_runtime.io_interfaces import RobotCommandSink


class KinovaVelocitySink(RobotCommandSink):
    def __init__(self):
        self.client = None
        try:
            from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient  # type: ignore
            self.BaseClient = BaseClient
        except Exception:
            self.BaseClient = None

    def bind(self, client):
        self.client = client

    def send_velocity(self, linear: np.ndarray, angular: np.ndarray) -> None:
        if self.client is None or self.BaseClient is None:
            return
        # Fill vendor-specific command here.
        _ = linear, angular
