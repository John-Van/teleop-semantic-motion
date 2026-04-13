from __future__ import annotations
from pathlib import Path
import torch
from torch.utils.data import Dataset
from src.common.io import load_npz


class DMPPairDataset(Dataset):
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.files = sorted(self.root.glob("*.npz"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        item = load_npz(self.files[idx])
        return {
            "theta_dh": torch.tensor(item["theta_dh"], dtype=torch.float32),
            "theta_ndh": torch.tensor(item["theta_ndh"], dtype=torch.float32),
            "label": torch.tensor(int(item["label"]), dtype=torch.long),
        }
