# `actual_application/` — embedded firmware

Firmware for the physical Dum-E controller (ESP32). The PC-side sender is `motor_controller.py` at the repo root.

## Layout

| Path | Purpose |
|---|---|
| `motor_control/motor_control.ino` | ESP32 sketch: reads serial CSV commands, applies calibration/limits, sends CubeMars CAN servo commands to 5 actuators, drives MG996R PWM gripper, reports `OK/FB/ERR`. |
| `motor_control/MotorConfig.h` | Board-level configuration (CAN pins/bitrate, motor IDs, PWM pin/range, limits, per-channel sign/offset calibration, watchdog timings). |
| `motor_control/AKMotorCAN.h/.cpp` | Minimal native CubeMars AK servo-mode CAN driver for ESP32 TWAI (position/speed command + feedback decode). |

## Serial protocol (PC -> ESP32)

115200 baud, newline-terminated CSV:

```text
base,joint1,joint2,joint3,gripper_roll,gripper
```

- `base..gripper_roll`: degrees (same logical units as `robot_state.json`)
- `gripper`: MG996R degrees (`0..180`) after PC-side conversion from normalized closure (`0..1`)

Replies include:
- `OK,<6 values>` accepted/applied values
- `FB,<6 values>` feedback/echo values (as implemented by firmware)
- `ERR:<reason>` rejected command / fault

## Notes

- This folder controls real hardware. Validate direction signs, offsets, and limits on a bench before mounting linkages.
- Keep `MotorConfig.h` limits aligned with `core/robot_contract.py`.
- A watchdog holds/re-sends the last pose after command timeout; it is not an emergency torque-off safety system.
