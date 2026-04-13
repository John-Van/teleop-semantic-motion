from __future__ import annotations
from collections import deque
import numpy as np
from src.common.labels import ID_TO_NAME
from src.hmtcn.inference import StreamInferencer
from src.hacvae.dmp import DMP, DMPConfig
from src.hacvae.runtime import HATrajectoryMapper
from src.teleop_runtime.phase_sync import ProgressPhaseSynchronizer
from src.teleop_runtime.shared_control import AdaptiveSharedController


class OnlineTeleopPipeline:
    def __init__(
        self,
        hmtcn_inferencer: StreamInferencer,
        mapper: HATrajectoryMapper,
        robot_sink,
        alpha_base_transit: float,
        alpha_base_precision: float,
        consistency_scale: float,
        num_basis: int = 20,
    ):
        self.hmtcn_inferencer = hmtcn_inferencer
        self.mapper = mapper
        self.robot_sink = robot_sink
        self.phase_sync = ProgressPhaseSynchronizer()
        self.shared_control = AdaptiveSharedController(alpha_base_transit, alpha_base_precision, consistency_scale)
        self.dmp = DMP(DMPConfig(n_basis=num_basis))
        self.segment_positions = deque(maxlen=240)
        self.current_label = None
        self.ref_traj = None
        self.x0 = None
        self.xg = None

    def _fit_and_map(self, positions: np.ndarray, label: int):
        theta_ndh = self.dmp.fit(positions)
        theta_dh = self.mapper.map_ndh_to_dh(theta_ndh, label)
        self.ref_traj = self.dmp.rollout(theta_dh, len(positions), positions.shape[-1])
        self.x0 = self.ref_traj[0]
        self.xg = self.ref_traj[-1]

    def step(self, state):
        infer = self.hmtcn_inferencer.step(
            {
                "position": state.position,
                "orientation": state.orientation,
                "linear_velocity": state.linear_velocity,
                "angular_velocity": state.angular_velocity,
                "linear_acceleration": np.zeros_like(state.linear_velocity),
                "angular_acceleration": np.zeros_like(state.angular_velocity),
            },
            state.handedness,
        )
        self.segment_positions.append(state.position.copy())

        if not infer["ready"] or not infer.get("stable", False):
            self.robot_sink.send_velocity(state.linear_velocity, state.angular_velocity)
            return {"mode": "direct"}

        label = infer["label"]
        conf = infer["confidence"]

        if state.handedness == 0 or label == 7:
            self.robot_sink.send_velocity(state.linear_velocity, state.angular_velocity)
            self.current_label = label
            return {"mode": "direct", "label": ID_TO_NAME[label], "confidence": conf}

        if self.current_label != label or self.ref_traj is None:
            if len(self.segment_positions) >= 20:
                positions = np.stack(self.segment_positions, axis=0)
                self._fit_and_map(positions, label)
            self.current_label = label

        if self.ref_traj is None:
            self.robot_sink.send_velocity(state.linear_velocity, state.angular_velocity)
            return {"mode": "direct"}

        progress = self.phase_sync.progress(state.position, self.x0, self.xg)
        idx = min(int(progress * (len(self.ref_traj) - 1)), len(self.ref_traj) - 1)
        x_ref = self.ref_traj[idx]
        next_idx = min(idx + 1, len(self.ref_traj) - 1)
        u_ref_linear = self.ref_traj[next_idx] - self.ref_traj[idx]
        u_ref_angular = np.zeros_like(state.angular_velocity)

        linear, angular, alpha = self.shared_control.blend(
            state.linear_velocity,
            state.angular_velocity,
            u_ref_linear,
            u_ref_angular,
            label,
            conf,
            state.position,
            x_ref,
        )
        self.robot_sink.send_velocity(linear, angular)
        return {
            "mode": "assist",
            "label": ID_TO_NAME[label],
            "confidence": conf,
            "alpha": alpha,
            "progress": progress,
        }
