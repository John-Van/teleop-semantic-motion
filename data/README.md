# Data layout

The repository expects file-based inputs and does not require public release of the original dataset.

## Recommended structure

```text
data/
├── subjects/
│   ├── S01/
│   │   └── session_01/
│   │       ├── mocap/
│   │       │   └── raw_markers.npz
│   │       ├── teleop/
│   │       │   └── raw_stream.npz
│   │       ├── labels/
│   │       │   ├── heuristic_labels.csv
│   │       │   └── final_labels.csv
│   │       └── segments/
│   │           └── meta_motion_segments.csv
│   └── ...
└── dmp_dataset/
```

## Required teleoperation stream fields

`raw_stream.npz` should contain arrays with the same sequence length:
- `time`
- `position`
- `orientation`
- `linear_velocity`
- `angular_velocity`
- `linear_acceleration`
- `angular_acceleration`
- `handedness`
- `active`
- `task_id`

## Label format

`final_labels.csv`:
- `frame`
- `label`
- `confidence`
- `source`

## Segment format

`meta_motion_segments.csv`:
- `segment_id`
- `start_frame`
- `end_frame`
- `label`
- `handedness`
- `task_id`
- `subject_id`
- `session_id`
