from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.common.metrics import frame_metrics, boundary_f1


@dataclass
class EpochStats:
    loss: float
    accuracy: float
    macro_f1: float
    boundary_f1: float


def hmtcn_loss(stage_logits, y, lambda_smooth: float):
    total = 0.0
    for logits in stage_logits:
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        prob = logits.softmax(dim=-1)
        smooth = torch.mean(torch.abs(prob[:, 1:] - prob[:, :-1]))
        total = total + ce + lambda_smooth * smooth
    return total / len(stage_logits)


def run_epoch(model, loader: DataLoader, optimizer, device, lambda_smooth: float, train: bool) -> EpochStats:
    model.train(train)
    total_loss = 0.0
    all_true = []
    all_pred = []

    for batch in tqdm(loader, leave=False):
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        handedness = batch["handedness"].to(device)

        with torch.set_grad_enabled(train):
            stage_logits = model(x, handedness)
            loss = hmtcn_loss(stage_logits, y, lambda_smooth)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * x.size(0)
        pred = stage_logits[-1].argmax(dim=-1).detach().cpu().numpy().reshape(-1)
        true = y.detach().cpu().numpy().reshape(-1)
        all_pred.extend(pred.tolist())
        all_true.extend(true.tolist())

    fm = frame_metrics(all_true, all_pred)
    bf1 = boundary_f1(all_true, all_pred)
    return EpochStats(
        loss=total_loss / max(len(loader.dataset), 1),
        accuracy=fm["accuracy"],
        macro_f1=fm["macro_f1"],
        boundary_f1=bf1,
    )
