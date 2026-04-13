# Repository map

## configs
Training and runtime parameters.

## data
Dataset root and format conventions.

## docs
Operational documentation, schema definitions, and setup notes.

## extras/reviewer_r2_comment5
Supplementary replay-based verification for the online execution layer.

## src/common
Shared utilities.

## src/hmtcn
Semantic parser:
- dataset loader
- model
- training loop
- stream inference

## src/hacvae
Parameter adaptation stack:
- DMP fitting and rollout
- dataset pairing
- model
- runtime mapping

## src/teleop_runtime
Online teleoperation logic:
- interfaces
- phase synchronization
- shared control
- runtime pipeline
- robot adapter

## src/mocap
Motion-capture wrapper, recorder, and calibration helpers.

## tools
Command-line entrypoints for training, fitting, recording, runtime, and labeling.
