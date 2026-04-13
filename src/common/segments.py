from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Segment:
    segment_id: str
    start_frame: int
    end_frame: int
    label: int
    handedness: int
    task_id: int
    subject_id: str
    session_id: str

    @property
    def length(self) -> int:
        return self.end_frame - self.start_frame + 1


def slice_segment(array: np.ndarray, segment: Segment) -> np.ndarray:
    return array[segment.start_frame : segment.end_frame + 1]


def load_segments_csv(path: str) -> list[Segment]:
    df = pd.read_csv(path)
    items = []
    for row in df.to_dict("records"):
        items.append(
            Segment(
                segment_id=str(row["segment_id"]),
                start_frame=int(row["start_frame"]),
                end_frame=int(row["end_frame"]),
                label=int(row["label"]),
                handedness=int(row["handedness"]),
                task_id=int(row["task_id"]),
                subject_id=str(row["subject_id"]),
                session_id=str(row["session_id"]),
            )
        )
    return items
