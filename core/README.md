# `core/` — shared contracts and state helpers

This folder contains the small shared primitives used by the GUI, language runtime, keyboard/vision controllers, pick-and-place code, and bridges. It has no hardware or UI dependencies.

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Package marker (`"Shared core helpers (contract, state IO, state mapping)."`). |
| `robot_contract.py` | Canonical joint limits/ranges (`JOINT_LIMITS`), normalized gripper closure semantics (`0.0=open`, `1.0=closed`), legacy percent-to-closure conversion (`normalize_gripper_value`), and Windows-safe atomic replace retry (`replace_with_retry`). |
| `state_utils.py` | Conversions between persisted state keys and `movements.robot_arm.JointAngles`: `state_to_angles()` and `pose_from_angles()`. Defines the canonical 6-key pose schema. |
| `state_io.py` | Atomic JSON writes (`write_json_atomic`) and pose-file writes (`write_pose_files`) with temp-file replace/cleanup behavior. Also includes `PoseRateLimiter` for throttled live pose publishing. |
| `simulation_bridge.py` | Validates and publishes GUI/sequence events to `simulation_bridge.json` (pose and pick-place event envelopes) using the shared contract. |

## State schema (canonical)

```json
{
  "base": 90.0,
  "joint1": 120.0,
  "joint2": -105.0,
  "joint3": -75.0,
  "gripper_roll": 0.0,
  "gripper": 0.5
}
```

- Angles are degrees.
- `gripper` is normalized closure in `[0, 1]`.
- `gripper_roll` is the persisted name for kinematic `joint4`.

## Design rules

- Keep limits/validation in `robot_contract.py` (single source of truth).
- Keep file writes atomic; readers may poll files while writers update them.
- Do not add GUI/model/hardware-specific logic here unless it is truly shared.
