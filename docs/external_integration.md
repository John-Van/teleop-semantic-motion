# External integration

This repository keeps the teleoperation boundary thin. To integrate with an existing stack:

1. Adapt the controller stream to `OperatorStateStream`
2. Adapt the robot command publisher to `RobotCommandSink`
3. Keep logging in `SessionLogger`
4. Preserve the output schema documented in `data/README.md`

## Integration points

- `src/teleop_runtime/io_interfaces.py`
- `src/teleop_runtime/kinova_adapter.py`

## Minimal flow

```text
controller pose/velocity -> runtime pipeline -> shared control -> robot command sink
```

## Notes

- Hardware-dependent SDK calls should remain in the adapter layer.
- The semantic parser and parameter mapping modules should remain hardware-agnostic.
