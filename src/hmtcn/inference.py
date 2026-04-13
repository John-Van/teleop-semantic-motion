from __future__ import annotations
from collections import deque, Counter
import numpy as np
import torch
from src.common.kinematics import build_feature_matrix


class StreamInferencer:
    def __init__(self, model, window: int, num_classes: int, threshold: float, stable_frames: int, device: str = "cpu"):
        self.model = model.eval().to(device)
        self.window = window
        self.num_classes = num_classes
        self.threshold = threshold
        self.stable_frames = stable_frames
        self.device = device
        self.buffer = deque(maxlen=window)
        self.pred_history = deque(maxlen=stable_frames)

    @torch.no_grad()
    def step(self, state: dict, handedness: int) -> dict:
        feat = build_feature_matrix({k: np.asarray(v)[None, ...] for k, v in state.items() if k != "handedness"})[0]
        self.buffer.append(feat)
        if len(self.buffer) < self.window:
            return {"ready": False}

        x = torch.tensor(np.stack(self.buffer)[None, ...], dtype=torch.float32, device=self.device)
        h = torch.tensor([handedness], dtype=torch.long, device=self.device)
        logits = self.model(x, h)[-1]
        prob = logits.softmax(dim=-1)[0, -1].cpu().numpy()
        pred = int(prob.argmax())
        conf = float(prob[pred])
        self.pred_history.append(pred)

        stable = len(self.pred_history) == self.stable_frames and len(set(self.pred_history)) == 1
        if not stable or conf < self.threshold:
            return {"ready": True, "label": self.num_classes - 1, "confidence": conf, "stable": False}
        return {"ready": True, "label": pred, "confidence": conf, "stable": True}
