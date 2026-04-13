from __future__ import annotations
import argparse
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from src.common.io import load_npz, save_npz, ensure_dir
from src.common.kinematics import build_feature_matrix
from src.hacvae.dmp import DMP, DMPConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-basis", type=int, default=20)
    args = parser.parse_args()

    out = ensure_dir(args.output)
    dmp = DMP(DMPConfig(n_basis=args.n_basis))

    segment_files = sorted(Path(args.data_root).glob("subjects/*/*/segments/meta_motion_segments.csv"))
    pair_count = 0

    for seg_path in segment_files:
        stream_path = seg_path.parent.parent / "teleop" / "raw_stream.npz"
        if not stream_path.exists():
            continue
        stream = load_npz(stream_path)
        positions = stream["position"]
        seg_df = pd.read_csv(seg_path)

        for label in sorted(seg_df["label"].unique().tolist()):
            dh = seg_df[(seg_df["label"] == label) & (seg_df["handedness"] == 0)]
            ndh = seg_df[(seg_df["label"] == label) & (seg_df["handedness"] == 1)]
            n = min(len(dh), len(ndh))
            if n == 0:
                continue
            dh = dh.head(n)
            ndh = ndh.head(n)
            for (_, a), (_, b) in zip(dh.iterrows(), ndh.iterrows()):
                y_dh = positions[int(a.start_frame) : int(a.end_frame) + 1]
                y_ndh = positions[int(b.start_frame) : int(b.end_frame) + 1]
                theta_dh = dmp.fit(y_dh)
                theta_ndh = dmp.fit(y_ndh)
                save_npz(
                    out / f"pair_{pair_count:06d}.npz",
                    theta_dh=theta_dh.astype(np.float32),
                    theta_ndh=theta_ndh.astype(np.float32),
                    label=np.array(int(label), dtype=np.int64),
                )
                pair_count += 1

    print(f"saved_pairs={pair_count}")

if __name__ == "__main__":
    main()
