from __future__ import annotations
import argparse
import time
import numpy as np
import torch
from src.common.io import read_yaml
from src.hmtcn.models import HMTCN
from src.hmtcn.inference import StreamInferencer
from src.hacvae.model import HACVAE
from src.hacvae.runtime import HATrajectoryMapper
from src.teleop_runtime.pipeline import OnlineTeleopPipeline
from src.teleop_runtime.io_interfaces import OperatorState, OperatorStateStream, RobotCommandSink


class DummyStateStream(OperatorStateStream):
    def __init__(self):
        self.t = 0.0

    def read(self) -> OperatorState:
        self.t += 1 / 90.0
        p = np.array([0.3 * self.t, 0.0, 0.0], dtype=np.float32)
        return OperatorState(
            timestamp=self.t,
            position=p,
            orientation=np.zeros(3, dtype=np.float32),
            linear_velocity=np.array([0.3 / 90.0, 0.0, 0.0], dtype=np.float32),
            angular_velocity=np.zeros(3, dtype=np.float32),
            handedness=1,
        )


class DummySink(RobotCommandSink):
    def send_velocity(self, linear: np.ndarray, angular: np.ndarray) -> None:
        print("cmd", linear.round(4).tolist(), angular.round(4).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--hmtcn", required=True)
    parser.add_argument("--hacvae", required=True)
    parser.add_argument("--steps", type=int, default=120)
    args = parser.parse_args()

    cfg = read_yaml(args.config)

    h_blob = torch.load(args.hmtcn, map_location="cpu")
    h_model = HMTCN(
        feature_dim=h_blob["feature_dim"],
        num_classes=h_blob["config"]["num_classes"],
        handedness_dim=h_blob["config"]["handedness_dim"],
        hidden_dim=h_blob["config"]["hidden_dim"],
        kernel_size=h_blob["config"]["kernel_size"],
        n_stages=h_blob["config"]["n_stages"],
        dropout=h_blob["config"]["dropout"],
    )
    h_model.load_state_dict(h_blob["model"])

    inferencer = StreamInferencer(
        h_model,
        cfg["window"],
        h_blob["config"]["num_classes"],
        cfg["confidence_threshold"],
        cfg["stable_frames"],
    )

    a_blob = torch.load(args.hacvae, map_location="cpu")
    a_model = HACVAE(
        theta_dim=a_blob["theta_dim"],
        latent_dim=a_blob["config"]["latent_dim"],
        cond_dim=a_blob["config"]["cond_dim"],
        hidden_dim=a_blob["config"]["hidden_dim"],
    )
    a_model.load_state_dict(a_blob["model"])
    mapper = HATrajectoryMapper(a_model)

    pipeline = OnlineTeleopPipeline(
        inferencer,
        mapper,
        DummySink(),
        cfg["alpha_base_transit"],
        cfg["alpha_base_precision"],
        cfg["consistency_scale"],
    )

    stream = DummyStateStream()
    for _ in range(args.steps):
        state = stream.read()
        out = pipeline.step(state)
        print(out)
        time.sleep(1 / cfg["rate_hz"])

if __name__ == "__main__":
    main()
