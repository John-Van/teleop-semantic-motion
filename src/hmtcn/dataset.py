from __future__ import annotations
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from src.common.io import load_npz
from src.common.kinematics import build_feature_matrix


class MetaMotionWindowDataset(Dataset):
    def __init__(self, root: str | Path, window: int = 90, split: str = "train", split_ratio: float = 0.8):
        self.root = Path(root)
        self.window = window
        self.items = []
        stream_files = sorted(self.root.glob("subjects/*/*/teleop/raw_stream.npz"))
        rng = random.Random(7)
        rng.shuffle(stream_files)
        n_train = int(len(stream_files) * split_ratio)
        if split == "train":
            stream_files = stream_files[:n_train]
        else:
            stream_files = stream_files[n_train:]
        for path in stream_files:
            data = load_npz(path)
            labels_path = path.parent.parent / "labels" / "final_labels.csv"
            if not labels_path.exists():
                continue
            labels = np.loadtxt(labels_path, delimiter=",", skiprows=1, usecols=1, dtype=np.int64)
            feats = build_feature_matrix(data)
            hand = data["handedness"].astype(np.int64)
            for end in range(window, len(feats)):
                self.items.append(
                    {
                        "x": feats[end - window : end],
                        "y": labels[end - window : end],
                        "handedness": int(np.bincount(hand[end - window : end]).argmax()),
                    }
                )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        return {
            "x": torch.tensor(item["x"], dtype=torch.float32),
            "y": torch.tensor(item["y"], dtype=torch.long),
            "handedness": torch.tensor(item["handedness"], dtype=torch.long),
        }
