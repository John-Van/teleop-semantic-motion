from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class EpochStats:
    loss: float


def kl_div(mu, logvar):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def run_epoch(model, loader: DataLoader, optimizer, device, beta: float, lambda_align: float, lambda_style: float, train: bool):
    model.train(train)
    total = 0.0

    for batch in tqdm(loader, leave=False):
        theta_dh = batch["theta_dh"].to(device)
        theta_ndh = batch["theta_ndh"].to(device)
        label = batch["label"].to(device)

        h_dh = torch.zeros_like(label)
        h_ndh = torch.ones_like(label)

        with torch.set_grad_enabled(train):
            theta_hat_dh, mu_dh, logvar_dh = model(theta_dh, h_dh, label)

            mu_dh_ref, _ = model.encode(theta_dh, h_dh, label)
            mu_ndh, logvar_ndh = model.encode(theta_ndh, h_ndh, label)
            z_ndh = mu_ndh
            theta_hat_from_ndh = model.decode(z_ndh, h_dh, label)

            rec = F.mse_loss(theta_hat_dh, theta_dh)
            kld = kl_div(mu_dh, logvar_dh) + kl_div(mu_ndh, logvar_ndh)
            align = F.mse_loss(mu_ndh, mu_dh_ref)
            style = F.mse_loss(theta_hat_from_ndh, theta_dh)
            loss = rec + beta * kld + lambda_align * align + lambda_style * style

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total += loss.item() * theta_dh.size(0)

    return EpochStats(loss=total / max(len(loader.dataset), 1))
