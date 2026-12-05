# DUM-E keyboard control

`keyboard_control.py` turns a Windows keyboard into a continuous controller for the six
values stored in `robot_state.json`. Holding a key jogs one joint; the existing
`servo_controller.py`, GUIs, and Simscape followers consume the state exactly as they do
for hand control and the natural-language brain.

`keyboard_gui.py` opens a Tkinter simulator driven by the same controller. It embeds the
same `movements/robot_arm.RobotView` renderer used by `movements/robot_arm_gui.py`, so the
3D picture updates live while you jog the arm.

The CLI uses `GetAsyncKeyState` through `ctypes`, so **Shift and arrow keys work without
installing a third-party package**. The GUI uses focused Tk key events instead, so keys
only move the arm while the simulator window has focus. The CLI is Windows-only; the GUI
needs a Python build with tkinter and matplotlib available.

## Quick start

From the repository root:

```powershell
.\.venv\Scripts\python.exe keyboard_control\keyboard_control.py
```

Show the controls without writing any state:

```powershell
.\.venv\Scripts\python.exe keyboard_control\keyboard_control.py --dry-run
```

Open the Tkinter simulator:

```powershell
.\.venv\Scripts\python.exe keyboard_control\keyboard_gui.py
```

Start the simulator in dry-run mode while tuning speeds:

```powershell
.\.venv\Scripts\python.exe keyboard_control\keyboard_gui.py --dry-run --speed 15 --grip-speed 0.3
```

Run the tests:

```powershell
.\.venv\Scripts\python.exe keyboard_control\test_keyboard_control.py
.\.venv\Scripts\python.exe keyboard_control\test_keyboard_gui.py
```

## Control map

| Key | Action |
|---|---|
| `A` / `D` | base yaw + / - |
| `W` / `S` | joint1 tilt - / + (clamped to `0..180`; `90` is straight up) |
| `Q` / `E` | joint2 tilt + / − |
| `Up` / `Down` | joint3 tilt + / − |
| `Left` / `Right` | gripper roll − / + |
| `Shift` / `V` | gripper open / close (`0 → 1`) |
| `R` | reset immediately to the default/home pose |
| `H` | move smoothly to the default/home pose |
| `P` | print the current pose once |
| `Esc` or `Ctrl+C` | stop and exit |

`R` is an immediate reset to the default pose. `H` is a smooth move: set the target once, then the normal
rate-limited loop eases the arm to the default pose. Opposing keys cancel, so holding
`A` and `D` together produces no base motion.

## Tkinter simulator

`keyboard_gui.py` accepts the same options as the CLI. The window has:

- the same key map above, read from focused Tk key events;
- a live 3D view using the `movements` renderer;
- live numeric values for all six state entries;
- an active-key readout;
- `Stop`/`Start`, `Reset`, `Home`, and `Print` buttons;
- a `Dry run` checkbox that can be toggled while the window is open;
- mouse-wheel zoom over the 3D canvas, plus `Zoom in`, `Zoom out`, and `Fit view` buttons.

The 3D view uses one fixed workspace box computed at startup. The box is centred on
`(0, 0, 0)`, so the arm origin is the centre of all three grid planes and their common
intersection. The grid, axis limits, base platform, and camera stay put while you jog;
only the arm artists update. The mouse wheel or Zoom buttons change that box on demand.
The grid uses a fixed 300 mm world scale (`0, 300, 600, 900, …`), the numeric labels and
X/Y/Z guides snap to that scale, and the view stays still again until you zoom again.
Zoom keeps the centre at the arm origin.
`Fit view` restores the original full-workspace box.

The simulator intentionally starts from the remembered pose and does **not** write a
file merely because it opened. It writes only after a pose change. Alt-tabbing away
clears held keys so the arm cannot keep jogging. `Esc` or `Ctrl+C` pauses the loop and
keeps the last written pose. The 3D toolbar can orbit and zoom the simulated arm.

## Inside Dum-E

`Dum-E.py` and `Dum-E-2finger.py` also have a **Keyboard** mode in the main GUI. It
imports this module as a library and reuses `KeyboardController`, `Settings`, the key
map, and the state writer; there is no second window and no duplicate controller.

- Select the `Keyboard` radio, click the Dum-E window, then hold keys.
- Keys are ignored while a text/entry field has focus, so typing commands is safe.
- `Start`/`Stop`, `Reset`, `Home`, `Print`, and `Dry run` work like the simulator.
- Switching to Command, Joint angles, or XYZ target stops jogging so only one writer
  touches `robot_state.json`.
- The main window's renderer and origin-centred zoom keep working during jogging.

## Behavior

- Reads the current pose from `robot_state.json` at startup, then `mind/robot_state.json`,
  then built-in defaults. Starting control never snaps to a preset.
- Jogs at a fixed velocity while a key is held and writes at 20 Hz by default. The CLI
  reads global key state; the GUI reads only keys held while its window has focus.
- Every value is clamped to the shared limits in `core/robot_contract.py`. The gripper uses the
  normalized `0..1` closure (`0` open, `1` closed); legacy `0..100` opening percentages are
  inverted on read.
- Writes the root `robot_state.json` and mirrors to `mind/robot_state.json`. Pass
  `--no-mirror` to disable the mirror, or `--state PATH` to use a different primary file.
- Uses the shared `replace_with_retry()` writer, so brief Windows file locks from the
  MATLAB follower or a JSON viewer do not crash the controller.
- `--dry-run` prints the pose without touching any file.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--state PATH` | root `robot_state.json` | Primary state file |
| `--no-mirror` | off | Skip `mind/robot_state.json` |
| `--poll SECONDS` | `0.05` | Control tick interval |
| `--speed DEG/S` | `45` | Base and joints 1–3 |
| `--roll-speed DEG/S` | `90` | Gripper roll |
| `--grip-speed PER/S` | `0.8` | Normalized gripper closure per second |
| `--dry-run` | off | Show the pose without writing |

For slower, finer motion:

```powershell
.\.venv\Scripts\python.exe keyboard_control\keyboard_control.py --speed 15 --roll-speed 30 --grip-speed 0.3
```

## Safety

- Do not run this at the same time as the hand controller or another writer to the same
  state file; the last writer wins.
- Keep the MATLAB/Simscape follower or servo bridge running if you want to see the arm move;
  this controller only writes state, it does not talk to hardware directly.
- If the state file is held open by an editor, writes retry briefly and then fail with a
  clear error. Close the editor and restart the controller.
- `Esc` or `Ctrl+C` leaves the arm holding the last written pose.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Keyboard control currently requires Windows` | Use the GUIs or hand controller on other platforms |
| CLI keys do nothing | Make sure the process is running; the reader polls global key state |
| GUI keys do nothing | Click the simulator window first; keys are ignored while another window has focus |
| Tk/matplotlib stack fails to load | Use the CLI, or install a Python build with tkinter and matplotlib |
| State file is not changing | Check `--dry-run`, `--state`, or file permissions |
| `Could not update ... file is locked` | Close anything holding `robot_state.json` open |
| Motion is too fast or too slow | Tune `--speed`, `--roll-speed`, and `--grip-speed` |


