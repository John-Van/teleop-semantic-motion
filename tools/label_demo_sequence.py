from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from src.common.io import load_npz


def heuristic_label(position, velocity, target, speed_lo, speed_hi, approach_radius):
    speed = float(np.linalg.norm(velocity))
    dist = float(np.linalg.norm(position - target))
    if speed < speed_lo and dist < approach_radius:
        return 5
    if dist < approach_radius and speed < speed_hi:
        return 4
    if dist < approach_radius and speed >= speed_hi:
        return 3
    if speed >= speed_hi:
        return 2
    return 7


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target", nargs=3, type=float, default=[0.5, 0.0, 0.0])
    parser.add_argument("--speed-lo", type=float, default=0.005)
    parser.add_argument("--speed-hi", type=float, default=0.03)
    parser.add_argument("--approach-radius", type=float, default=0.08)
    args = parser.parse_args()

    stream = load_npz(args.input)
    position = stream["position"]
    velocity = stream["linear_velocity"]
    target = np.array(args.target, dtype=np.float32)

    labels = []
    confs = []
    for i in range(len(position)):
        label = heuristic_label(position[i], velocity[i], target, args.speed_lo, args.speed_hi, args.approach_radius)
        conf = 0.9 if label != 7 else 0.5
        labels.append(label)
        confs.append(conf)

    df = pd.DataFrame(
        {
            "frame": np.arange(len(labels)),
            "label": labels,
            "confidence": confs,
            "source": ["heuristic"] * len(labels),
        }
    )
    df.to_csv(args.output, index=False)
    print(args.output)

if __name__ == "__main__":
    main()
