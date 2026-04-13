from __future__ import annotations
import argparse
import torch
from torch.utils.data import DataLoader, random_split
from src.common.io import read_yaml, ensure_dir
from src.common.seeding import seed_everything
from src.hacvae.dataset import DMPPairDataset
from src.hacvae.model import HACVAE
from src.hacvae.engine import run_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--save-dir", required=True)
    args = parser.parse_args()

    cfg = read_yaml(args.config)
    seed_everything(cfg["seed"])
    save_dir = ensure_dir(args.save_dir)

    ds = DMPPairDataset(args.data_root)
    n_val = max(1, int(0.2 * len(ds)))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    theta_dim = ds[0]["theta_dh"].numel()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HACVAE(theta_dim=theta_dim, latent_dim=cfg["latent_dim"], cond_dim=cfg["cond_dim"], hidden_dim=cfg["hidden_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    best = 1e9
    for epoch in range(cfg["epochs"]):
        train_stats = run_epoch(model, train_loader, optimizer, device, cfg["beta"], cfg["lambda_align"], cfg["lambda_style"], train=True)
        val_stats = run_epoch(model, val_loader, optimizer, device, cfg["beta"], cfg["lambda_align"], cfg["lambda_style"], train=False)
        print(f"epoch={epoch+1} train_loss={train_stats.loss:.4f} val_loss={val_stats.loss:.4f}")
        if val_stats.loss < best:
            best = val_stats.loss
            torch.save({"model": model.state_dict(), "config": cfg, "theta_dim": theta_dim}, save_dir / "best.pt")

if __name__ == "__main__":
    main()
