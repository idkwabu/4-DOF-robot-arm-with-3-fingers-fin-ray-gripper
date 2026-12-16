# `pick_place_demo` folder

This folder contains the shared ball pick-and-place **GUI, controller, tests, and
calculation notes** for Dum-E. The pure sequencing/IK-independent logic lives in
`movements/pick_place.py`; this folder adapts that logic to Tk, Matplotlib, state
files, and the optional motor bridge.

## Scope

Covered here:

- `__init__.py`
- `ball_pick_place_demo.py`
- `pick_place_gui.py`
- `pick_place_calculations.md`
- `pick_place_test_support.py`
- `pick_place_controller_test.py`
- `pick_place_geometry_test.py`
- `pick_place_sequence_test.py`

Not covered:

- `ball_grabbing_plan.txt` — intentionally excluded.
- `__pycache__/` — generated Python bytecode.

## Quick map

| File | Role | Change here when… |
| --- | --- | --- |
| `__init__.py` | Marks the folder as a package and states ownership. | Almost never. |
| `ball_pick_place_demo.py` | Thin standalone Tk launcher. | Changing window layout or launcher-only wiring. Keep logic out of this file. |
| `pick_place_gui.py` | Shared drawing helpers, IK/FK adapters, state writer, and `PickPlaceController`. | Changing UI behavior, map/3D rendering, timing, or state writes. |
| `pick_place_calculations.md` | Math/derivation reference for zones, hover, waypoints, roll, and timing. | Correcting derived numbers or explaining why the geometry works. |
| `pick_place_test_support.py` | Shared fixtures and fakes for the three test modules. | Updating common home pose, IK/FK helpers, or expected waypoint names. |
| `pick_place_controller_test.py` | Controller behavior tests. | Covering click/preview/run/stop, mode switches, config binding, and writes. |
| `pick_place_geometry_test.py` | Map, view, collision, and rendering tests. | Covering annulus math, view limits, and finger/ball clearance. |
| `pick_place_sequence_test.py` | Sequencing, hover, mode, randomness, and frame tests. | Covering the ten waypoints, `auto`/`down`, roll, and animation frames. |

## Architecture

The dependency direction is deliberate:

```text
movements/pick_place.py        pure plan: waypoints + frames, no Tk/JSON/hardware
        ↓
pick_place_gui.py              shared presentation + stateful controller
        ↓
ball_pick_place_demo.py        thin standalone window
        ↓
Dum-E.py / Dum-E-2finger.py    embed the same controller as an app mode
```

`pick_place_gui.py` injects IK and FK into the pure planner, so the same sequence
can drive the live GUI, the standalone demo, and tests with fake solvers. The
launcher only builds widgets and delegates to `PickPlaceController`; it also
re-exports constants for older scripts and tests. Do not move shared behavior
back into the launcher.

## Entry points

### Standalone window

From the project root:

```powershell
python pick_place_demo/ball_pick_place_demo.py
```

`main()` sets `matplotlib` to `TkAgg`, creates a `tk.Tk()` root, constructs
`BallPickPlaceDemo`, and starts `mainloop()`. The class binds the Matplotlib map
click event to the controller.

### Embedded mode

`Dum-E.py` and `Dum-E-2finger.py` construct their own Tk widgets and pass them to
`gui.PickPlaceController`. They do not create a second controller implementation.
`Dum-E.py` also passes `on_state_write` so the main app can refresh its pose
labels when a waypoint is written.

## `pick_place_gui.py`

### Constants and paths

- `STATE_FILE` is always `<project root>/mind/robot_state.json`.
- `ROOT_STATE_FILE` is `<project root>/robot_state.json`; it is written **only**
  when the *Mirror to motors* checkbox is on.
- `HOME_STATE` is `mind.DEFAULT_STATE`. Current home pose is
  `base=90`, `joint1=120`, `joint2=-105`, `joint3=-75`,
  `gripper_roll=0`, `gripper=0.5`.
- `HOME_ANGLES` is that state converted to a `ra.JointAngles` with the grip
  opening from `pp.HOME_OPENING`.
- `ZONES` contains only the green drop tray. The pick area is the blue XY
  annulus drawn on the map, not a closed collision zone.
- `PICK_INNER_RADIUS_MM` accounts for the largest ball plus collision margin.
- `PICK_OUTER_RADIUS_MM` and `PICK_OUTER_RADIUS_DOWN_MM` follow the `auto` and
  strict `down` reach envelopes.
- 3D limits are fixed so the camera does not jump when the ball or drop point
  changes. The simulation frame is wider than the reach ring but is not
  selectable.

### Helpers

- `make_map_figure()` / `new_map_canvas()` create the top-down map without
  packing it.
- `normalize_joint3_mode()` accepts only `"auto"` and `"down"`.
- `reach_radius_for()` returns the active mode's outer radius.
- `is_reachable_spawn()` checks an XY coordinate against the active annulus.
- `draw_reachability_map()` draws the blue reachable disc, inner clearance
  circle, base, drop tray, grid, and selected spawn marker.
- `draw_3d_reach_boundary()` draws the floor reach ring.
- `draw_3d_simulation_frame()` draws the wider dotted view frame.
- `make_ik(config)` returns a limit-aware IK solver bound to one config.
- `make_fk(config)` returns grip-point FK bound to one config.
- `write_pose_state(pose, mirror_to_motors)` validates and saves the six-key pose, then
  mirrors it to the root state file only when requested.

### `PickPlaceController`

The controller owns selection, preparation, animation, and teardown.

Key constructor inputs:

- Tk widgets: `root`, buttons, status variable, mirror variable.
- Matplotlib objects: `view`, `canvas`, `map_ax`, `map_canvas`.
- Active `config`, optional `home_angles`, initial `joint3_mode`.
- `draw_pose` callback supplied by the host.
- Optional `on_state_write` and `on_reach_change` hooks.

Important methods:

- `select_spawn_point(x, y)` — accepts an exact map coordinate inside the blue
  annulus and only previews; it never starts the run.
- `preview_selected()` — keeps the chosen spawn XY but rerolls drop point and
  ball radius.
- `prepare(...)` — calls `pp.build_sequence()`, stores waypoints, builds frames
  with `pp.build_frames()`, and draws the first frame.
- `run()` — rerolls drop/radius once more, then starts wall-clock pacing.
- `tick()` / `after_fired()` — redraw by elapsed time and write every crossed
  waypoint exactly once. Slow redraws may skip displayed frames but not writes.
- `set_joint3_mode(value)` — stops a running sequence, updates the reach
  envelope, clears an invalid spawn, and rebuilds the preview when possible.
- `reset()` — removes the ball, disarms **Run**, returns to home, and restores
  the default status.
- `stop()` / `finish()` / `close()` — shared teardown with optional `after`
  cancellation.

`_animation_timing()` uses `ra.VIZ_ANIM_FRAMES` with the shared 16 ms cadence.
Simulation-only runs use a short two-frame dwell; mirrored runs keep the longer
motor settle time.

## `ball_pick_place_demo.py`

This is the thin window. `BallPickPlaceDemo`:

- creates the control panel, map canvas, and 3D canvas;
- creates `mirror_var` with `False` and `j3_var` with `"auto"`;
- constructs one `PickPlaceController`;
- provides `_draw_pose()` and `_redraw_pick_reach()` callbacks;
- exposes compatibility shorthands and properties used by older tests/scripts;
- destroys the window through `close()`.

The operator flow is: click in the blue map → preview a pose → optionally change
`J3 mode` → press **Run sequence** → **Stop** or **Clear selection** as needed.
Every run keeps the clicked spawn point but rolls a fresh drop point and ball
radius.

## `pick_place_calculations.md`

This is the “why” document. It covers the coordinate/link model, spawn and drop
zones, hover height, the ten waypoints, `auto` versus `down`, world-fixed roll,
why the tool does not twist, animation timing, and verification. Read it before
changing geometric constants; do not duplicate its derivations in the README.

## Tests

All three test modules use real IK/FK from `movements.robot_arm` plus lightweight
Tk/Matplotlib fakes. No display or hardware is required.

From the project root:

```powershell
python -B -W error -m unittest pick_place_demo.pick_place_controller_test pick_place_demo.pick_place_geometry_test pick_place_demo.pick_place_sequence_test
```

Expected: **60 tests, OK**.

| Module | Covers |
| --- | --- |
| `pick_place_controller_test.py` | Map click preview, run/stop, mode changes, config-bound IK/FK, state paths, timing, mirror dwell, and one write per waypoint. |
| `pick_place_geometry_test.py` | Worst-case ball clearance, annulus acceptance, map marker, fixed 3D limits, reach/simulation boundaries, finger/ball collision, and rendering. |
| `pick_place_sequence_test.py` | Hover formula, surfaces, `auto`/`down`, ten named poses, roll modes, limit validity, randomness seeds, ball radius, and frame construction. |

`pick_place_test_support.py` centralizes the shared home fixture, expected
waypoint names, and real/fake IK-FK adapters so the test files stay focused.
`HOME_STATE` derives from `gui.HOME_STATE`, which derives from
`mind.DEFAULT_STATE`; do not introduce another independent home constant here.

## Invariants to preserve

- Pure planning stays in `movements/pick_place.py`; this folder owns presentation
  and orchestration only.
- Home comes from `mind.DEFAULT_STATE`, not a local copy.
- A waypoint pose has exactly these six keys: `base`, `joint1`, `joint2`,
  `joint3`, `gripper_roll`, `gripper`.
- Hover height is `max(z_pick, z_drop) + 150 mm`.
- `auto` uses the `95–925 mm` collision-tested annulus; strict `down` uses `95–550 mm`.
- Far `down` picks hover inward at `500 mm` and descend with a vertical tool;
  the grasp still targets the exact ball centre.
- Clicking the map never starts a run; **Run sequence** always rerolls.
- Motor mirroring is opt-in and off by default.
- No uncommanded gripper twist. Default roll is world-aligned; an explicit
  numeric roll disables that choice.
- The zero-roll renderer frame remains arm-aligned.
- Slow redraws may skip displayed frames, but every waypoint must still be
  written exactly once.
- Importing this folder must not move hardware or write state files.

## Related files outside this folder

| File | Relationship |
| --- | --- |
| `movements/pick_place.py` | Pure sequence, zones, hover, roll, and frame builder. |
| `movements/robot_arm.py` | FK/IK, joint limits, renderer, shared animation constants. |
| `mind/mind.py` | `DEFAULT_STATE`, `save_pose_state()`, and state validation. |
| `Dum-E.py` | Embeds the shared controller as the Pick & place mode. |
| `Dum-E-2finger.py` | Embeds the same controller with a two-finger config. |
| `motor_controller.py` | Reads the optional root state mirror when mirroring is enabled. |

## Verification after changes

For any change in this folder, rerun the full verification gate, not just these
tests. At minimum the pick/place suite must stay at **60 tests, 0 failures,
0 skips**, and the generated function matrix must remain at **0 FAIL** and
**0 SKIPPED**.

