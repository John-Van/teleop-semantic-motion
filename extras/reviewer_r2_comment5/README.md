# Supplementary replay-based validation

This folder provides a compact controlled evaluation for the online execution layer.

## Purpose

The script isolates:
- fixed-clock reference rollout
- progress-driven phase synchronization
- adaptive shared control

It is intentionally separated from the main runtime.

## Run

```bash
python extras/reviewer_r2_comment5/replay_shared_control_eval.py
```

## Outputs

- `trajectory_comparison.png`
- `metric_summary.png`
- `metrics.csv`
