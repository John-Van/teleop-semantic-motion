# Dataset specification

## Sampling

The recommended sampling rate is 90 Hz for both motion capture and teleoperation streams.

## Teleoperation stream

A stream file is stored as `.npz`.

### Required keys

- `time`: `(T,)`
- `position`: `(T, 3)`
- `orientation`: `(T, 3)` or `(T, 4)`
- `linear_velocity`: `(T, 3)`
- `angular_velocity`: `(T, 3)`
- `linear_acceleration`: `(T, 3)`
- `angular_acceleration`: `(T, 3)`
- `handedness`: `(T,)`, values in `{0, 1}`
- `active`: `(T,)`, values in `{0, 1}`
- `task_id`: `(T,)`

## Motion-capture stream

A raw marker file is stored as `.npz`.

### Required keys

- `time`: `(T,)`
- `marker_names`: `(M,)`
- `markers`: `(T, M, 3)`
- `visibility`: `(T, M)`

## Segment pairing for parameter adaptation

The DMP dataset builder produces one file per segment pair.

### Keys

- `theta_dh`
- `theta_ndh`
- `label`
- `subject_id`
- `task_id`
- `segment_id_dh`
- `segment_id_ndh`

## Label set

Recommended default label mapping:
- `0`: pick_up
- `1`: move_out
- `2`: transit
- `3`: approach_withdraw
- `4`: pose_adjust
- `5`: hover
- `6`: assembly
- `7`: unknown
