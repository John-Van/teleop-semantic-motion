from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from src.common.io import read_yaml, ensure_dir
from src.common.seeding import seed_everything
from src.hmtcn.dataset import MetaMotionWindowDataset
from src.hmtcn.models import HMTCN
from src.hmtcn.engine import run_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--save-dir", required=True)
    args = parser.parse_args()

    cfg = read_yaml(args.config)
    seed_everything(cfg["seed"])
    save_dir = ensure_dir(args.save_dir)

    train_ds = MetaMotionWindowDataset(args.data_root, window=cfg["window"], split="train", split_ratio=cfg["train_split"])
    val_ds = MetaMotionWindowDataset(args.data_root, window=cfg["window"], split="val", split_ratio=cfg["train_split"])

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    feature_dim = train_ds[0]["x"].shape[-1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HMTCN(
        feature_dim=feature_dim,
        num_classes=cfg["num_classes"],
        handedness_dim=cfg["handedness_dim"],
        hidden_dim=cfg["hidden_dim"],
        kernel_size=cfg["kernel_size"],
        n_stages=cfg["n_stages"],
        dropout=cfg["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    best = -1.0
    for epoch in range(cfg["epochs"]):
        train_stats = run_epoch(model, train_loader, optimizer, device, cfg["lambda_smooth"], train=True)
        val_stats = run_epoch(model, val_loader, optimizer, device, cfg["lambda_smooth"], train=False)
        score = val_stats.macro_f1 + val_stats.boundary_f1
        print(
            f"epoch={epoch+1} "
            f"train_loss={train_stats.loss:.4f} "
            f"val_loss={val_stats.loss:.4f} "
            f"val_acc={val_stats.accuracy:.4f} "
            f"val_mf1={val_stats.macro_f1:.4f} "
            f"val_bf1={val_stats.boundary_f1:.4f}"
        )
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "config": cfg, "feature_dim": feature_dim}, save_dir / "best.pt")

if __name__ == "__main__":
    main()
