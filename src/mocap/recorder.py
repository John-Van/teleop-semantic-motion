from __future__ import annotations
from pathlib import Path
import time
import numpy as np
from src.common.io import save_npz, ensure_dir


class MocapRecorder:
    def __init__(self, client, output_path: str | Path, duration: float | None = None):
        self.client = client
        self.output_path = Path(output_path)
        self.duration = duration

    def run(self):
        ensure_dir(self.output_path.parent)
        rows = []
        t0 = time.time()
        self.client.start()
        try:
            while True:
                frame = self.client.read_frame()
                rows.append(frame)
                if self.duration is not None and time.time() - t0 >= self.duration:
                    break
                time.sleep(1 / 90.0)
        finally:
            self.client.stop()

        marker_names = rows[-1]["marker_names"]
        times = np.array([r["time"] for r in rows], dtype=np.float64)
        markers = np.stack([r["markers"] for r in rows], axis=0)
        visibility = np.stack([r["visibility"] for r in rows], axis=0)
        save_npz(
            self.output_path,
            time=times,
            marker_names=marker_names,
            markers=markers,
            visibility=visibility,
        )
        return self.output_path
