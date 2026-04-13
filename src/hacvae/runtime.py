from __future__ import annotations
import numpy as np
import torch


class HATrajectoryMapper:
    def __init__(self, model, device: str = "cpu"):
        self.model = model.eval().to(device)
        self.device = device

    @torch.no_grad()
    def map_ndh_to_dh(self, theta_ndh: np.ndarray, meta_motion: int) -> np.ndarray:
        theta = torch.tensor(theta_ndh[None, :], dtype=torch.float32, device=self.device)
        h_ndh = torch.tensor([1], dtype=torch.long, device=self.device)
        h_dh = torch.tensor([0], dtype=torch.long, device=self.device)
        mm = torch.tensor([meta_motion], dtype=torch.long, device=self.device)
        mu, _ = self.model.encode(theta, h_ndh, mm)
        theta_hat = self.model.decode(mu, h_dh, mm)
        return theta_hat[0].cpu().numpy()
