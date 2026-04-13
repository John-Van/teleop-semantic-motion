from __future__ import annotations
from pathlib import Path
import ctypes
import numpy as np


class NokovClient:
    def __init__(self, sdk_path: str | None = None):
        self.sdk = None
        self.sdk_path = sdk_path
        if sdk_path is not None:
            path = Path(sdk_path)
            if path.exists():
                self.sdk = ctypes.cdll.LoadLibrary(str(path))

    def start(self) -> None:
        return

    def stop(self) -> None:
        return

    def read_frame(self) -> dict:
        # Replace this stub with the local SDK bindings.
        return {
            "time": 0.0,
            "marker_names": np.array(["wrist_l", "wrist_r"], dtype=object),
            "markers": np.zeros((2, 3), dtype=np.float32),
            "visibility": np.ones((2,), dtype=np.int32),
        }
