# `gui/` — desktop GUI components

Reusable Tkinter/Matplotlib GUI pieces for the Dum-E desktop apps. The top-level `Dum-E.py` and `Dum-E-2finger.py` compose these modules with the shared kinematics (`movements/robot_arm.py`) and state helpers (`core/`).

## Files

| File | Purpose |
|---|---|
| `__init__.py` | Package marker. |
| `robot_arm_gui.py` | Main standalone kinematics GUI (forward/inverse/reachability/verification/visualization workflows) and pose persistence hooks. |
| `robot_arm_2finger_gui.py` | 2-finger variant of the arm GUI configuration. |
| `widgets.py` | Reusable Tk widgets/helpers (field grids, output panels, validation/number parsing helpers, joint/target input controls). |
| `view_limits.py` | 3D view-box math: origin-centered limits, fixed grid ticks/step (`GRID_STEP_MM`), zoom factor limits, and frame pacing constants. |
| `view.py` | View-limit application/fitting helpers for the Matplotlib 3D axes. |
| `pose.py` | Resolves XYZ panel input into an IK pose and verifies the result (FK error check) before acceptance. |
| `animation.py` | Frame-stepping animation state machine used by GUI playback (prepare/step/stop/finish). |

## How it fits

- `dume_compat.py` adapts legacy names and provides the shared renderer/config surface used by the main apps.
- `pick_place_demo/` owns the pick-and-place controller/UI logic; the main apps embed it as a mode.
- GUI code should call shared math in `movements/robot_arm.py` and shared state/contract helpers in `core/` instead of duplicating formulas.

## Running

```bash
python gui/robot_arm_gui.py
python gui/robot_arm_2finger_gui.py
```

(For the full product UI, run `python Dum-E.py` from the repo root.)
