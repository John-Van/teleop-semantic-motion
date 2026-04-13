# Teleop Semantic Motion

A modular codebase for operator-in-the-loop robotic teleoperation with semantic parsing, parameter-space motion adaptation, online execution, and motion-capture data tools.

## Overview

This repository is organized around four main workflows:

1. **Operator-side semantic parsing**
   - Multi-stage causal temporal convolution for online meta-motion recognition
   - Stable segment extraction with confidence gating and unknown-state handling

2. **Parameter-space motion adaptation**
   - DMP fitting and rollout
   - Conditional latent mapping for style-consistent trajectory adaptation

3. **Online teleoperation runtime**
   - Real-time semantic inference
   - Progress-driven phase synchronization
   - Adaptive shared control for reference blending

4. **Motion-capture data collection**
   - Optical motion capture interface
   - Session recording
   - Offline calibration and data export

A supplementary evaluation folder is also included for controlled replay-based validation of the online execution layer.

## Repository layout

```text
teleop-semantic-motion/
├── configs/
├── data/
├── docs/
├── extras/
├── requirements/
├── src/
└── tools/
```

See [docs/repository_map.md](docs/repository_map.md) for a detailed map.

## Environment

- Python 3.10+
- Linux is recommended for the online runtime
- CUDA is optional but recommended for training
- ROS 2 is optional for teleoperation deployment
- Vendor SDKs are optional and are not redistributed in this repository

## Main dependencies

Install the base environment first, then choose optional groups as needed.

```bash
pip install -r requirements/core.txt
pip install -r requirements/teleop.txt
pip install -r requirements/mocap.txt
```

## Data organization

This repository does not require public release of the original dataset. All training and runtime entrypoints are built around file-level interfaces.

Expected dataset structure is documented in:
- [data/README.md](data/README.md)
- [docs/dataset_spec.md](docs/dataset_spec.md)

## Quick start

### 1. Build heuristic labels for a raw demonstration sequence

```bash
python tools/label_demo_sequence.py \
  --input data/subjects/S01/session_01/teleop/raw_stream.npz \
  --output data/subjects/S01/session_01/labels/heuristic_labels.csv
```

### 2. Train the semantic parser

```bash
python tools/train_hmtcn.py \
  --config configs/hmtcn.yaml \
  --data-root data \
  --save-dir outputs/hmtcn
```

### 3. Fit DMP parameters

```bash
python tools/fit_dmp_dataset.py \
  --data-root data \
  --output data/dmp_dataset
```

### 4. Train the parameter adaptation model

```bash
python tools/train_hacvae.py \
  --config configs/hacvae.yaml \
  --data-root data/dmp_dataset \
  --save-dir outputs/hacvae
```

### 5. Run the online teleoperation runtime

```bash
python tools/run_teleop_runtime.py \
  --config configs/teleop.yaml \
  --hmtcn outputs/hmtcn/best.pt \
  --hacvae outputs/hacvae/best.pt
```

### 6. Run the supplementary replay-based evaluation

```bash
python extras/reviewer_r2_comment5/replay_shared_control_eval.py
```

## Motion-capture workflow

A reference motion-capture workflow is provided for optical systems and marker-based upper-limb recording. The code uses a thin wrapper pattern so vendor SDK calls can be localized in one place.

Use:

```bash
python tools/record_nokov_session.py \
  --config configs/teleop.yaml \
  --output data/subjects/S01/session_01/mocap/raw_markers.npz
```

## External teleoperation stack integration

If an existing teleoperation/control repository is already available, integrate it through the stream and robot interfaces in:

- `src/teleop_runtime/io_interfaces.py`
- `src/teleop_runtime/kinova_adapter.py`
- `docs/external_integration.md`

The repository intentionally keeps these boundaries narrow:
- one interface for operator state input
- one interface for robot command output
- one session logger for synchronization and replay


## License

MIT License
