from __future__ import annotations
import argparse
import numpy as np
import torch
from src.common.io import load_npz, read_yaml
from src.common.kinematics import build_feature_matrix
from src.common.labels import ID_TO_NAME
from src.hmtcn.models import HMTCN
from src.hmtcn.inference import StreamInferencer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    cfg = read_yaml(args.config)
    blob = torch.load(args.checkpoint, map_location="cpu")
    model = HMTCN(
        feature_dim=blob["feature_dim"],
        num_classes=cfg["num_classes"],
        handedness_dim=cfg["handedness_dim"],
        hidden_dim=cfg["hidden_dim"],
        kernel_size=cfg["kernel_size"],
        n_stages=cfg["n_stages"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(blob["model"])
    inferencer = StreamInferencer(model, cfg["window"], cfg["num_classes"], cfg["confidence_threshold"] if "confidence_threshold" in cfg else 0.85, cfg.get("stable_frames", 10))

    stream = load_npz(args.input)
    feats = build_feature_matrix(stream)
    handedness = stream["handedness"].astype(np.int64)
    for i in range(len(feats)):
        state = {
            "position": stream["position"][i],
            "orientation": stream["orientation"][i],
            "linear_velocity": stream["linear_velocity"][i],
            "angular_velocity": stream["angular_velocity"][i],
            "linear_acceleration": stream["linear_acceleration"][i],
            "angular_acceleration": stream["angular_acceleration"][i],
        }
        out = inferencer.step(state, int(handedness[i]))
        if out.get("ready", False):
            print(i, ID_TO_NAME[out["label"]], f"{out['confidence']:.3f}", out.get("stable", False))

if __name__ == "__main__":
    main()
