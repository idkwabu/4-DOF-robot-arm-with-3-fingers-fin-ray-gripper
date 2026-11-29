# DUM-E palm-pose IK hand control

`vision/hand_recognition.py` turns palm pose from a webcam into the six values stored in
`robot_state.json`. It uses the MediaPipe Tasks hand landmarker, applies Cartesian inverse
kinematics from `movements/robot_arm.py`, and writes smoothed poses at 20 Hz so the existing
`servo_controller.py` can stream them to the Arduino.

One hand controls the whole arm. If both hands are visible, the one with the highest
MediaPipe confidence is used. If the active hand changes or is lost long enough, the
controller automatically recalibrates against the new hand and the arm's current pose, so
there is no jump.

This replaces the earlier finger-bend mapping: finger bends no longer drive individual
joints.

## What this feature does

This is a **continuous controller**, not a gesture launcher. While the program is running:

- one visible hand is measured every camera frame;
- the measurement is compared with a neutral pose captured at startup;
- the difference becomes a Cartesian target for the grip point plus a wrist pitch and roll;
- `movements/robot_arm.py` solves inverse kinematics for the base, shoulder, and elbow;
- smoothing and rate limits make the motion gradual;
- the resulting six joint values are written to `robot_state.json` at 20 Hz, where
  `servo_controller.py` can pick them up.

You do not need to hold a pose still to issue a command. Moving your palm left/right,
up/down, closer/farther, tilting it, rolling it, and pinching your thumb and index finger
move the arm continuously.

---

## Control map

| Hand measurement | Where it comes from | Robot output | Behaviour |
|---|---|---|---|
| Palm centre left/right | Mean of wrist and four MCP points in the image | `base` | Offset from neutral, scaled by `--base-span`; IK resolves it with `atan2(y, x)` |
| Palm forward/back | Apparent hand size: wrist → middle MCP pixel span | radial reach | Larger hand = closer = shorter reach; inverse-depth proxy |
| Palm up/down | Same palm centre, image `y` | height (`z`) | Up in the image raises the grip point, scaled by `--height-span` |
| Palm tilt / pitch | Tilt of the 3D palm normal | `joint3` | Wrist pitch, offset from the neutral `joint3` angle |
| Palm roll | Rotation of the palm normal about the forearm axis | `gripper_roll` | Roll, offset from the neutral `gripper_roll` |
| Thumb–index pinch | Thumb-tip/index-tip distance divided by hand size | `gripper` | Pinched = 1 (closed), neutral pinch = captured gripper value, wider = toward 0 (open) |

At neutral, every mapped value equals the arm pose captured during calibration. Moving away
from neutral changes the corresponding output proportionally; the controller never snaps to
a preset.

Left and right hands are interchangeable: the same mapping is applied to whichever hand is
active. Handedness labels are only used to notice when a different hand takes over.

All outputs are clamped to the shared limits in `robot_contract.py`; `gripper` is a
normalized closure clamped to 0..1 (0 = fully open, 1 = closed). If a target is outside the
reachable workspace or violates a joint limit, the
previous pose is held instead of snapping. Older state files that used `gripper: 0..100`
opening percentages are inverted to `0..1` closure when loaded; every write uses the
normalized range.

### Calibration reference

At startup the controller:

1. reads the current pose from `robot_state.json` (falling back to
   `mind/robot_state.json`, then built-in defaults),
2. asks you to hold one hand relaxed in front of the camera for three seconds,
3. records the neutral palm centre, apparent hand size, 3D palm normal, forearm axis, and
   pinch ratio,
4. computes the current grip point with forward kinematics from that arm pose.

Neutral hand = **no change** from the arm pose captured in step 1. Starting control never
snaps the arm to a preset.

### Hand selection behavior

- **One hand visible:** that hand is the controller.
- **Two hands visible:** the hand with the higher MediaPipe handedness confidence is used.
- **Another hand becomes dominant:** the new hand immediately becomes neutral, and the
  arm's current pose becomes the new baseline. This prevents a jump when you switch hands.
- **Hand briefly lost:** tracking continues through the `--hand-loss-grace` window.
- **Hand lost longer than the grace period:** all joints hold their last values.
- **Hand returns after a hold:** it is treated as a new neutral hand and the current arm
  pose is rebaselined again.

Handedness is not used to decide which joint moves. A left hand and a right hand both move
the same outputs; only the active hand's measurements matter.

### Preview overlay

The preview always draws MediaPipe landmarks plus the segments that drive the robot. Labels
are drawn after the mirror flip so they stay readable.

| Label | Color | Meaning |
|---|---|---|
| `BASE` | cyan | Palm centre → base rotation |
| `REACH` | light blue | Wrist → middle MCP → forward/back reach |
| `Z` | green | Palm vertical position → height |
| `PITCH` | orange | Palm normal → wrist pitch |
| `ROLL` | magenta | Knuckle line → palm roll |
| `GRIP` | yellow | Thumb–index line → gripper |

Use `--no-landmarks` to hide all overlays. Use `--no-mirror` if the preview is mirrored in a
way you do not want.

---

## Install

From the repository root, using the project virtual environment:

```powershell
.venv\Scripts\python.exe -m pip install -r vision/requirements.txt
```

Or manually:

```powershell
.venv\Scripts\python.exe -m pip install opencv-python mediapipe
```

`numpy` is already required by the rest of the project. OpenCV and MediaPipe are imported
lazily, so the mapping helpers and tests still import without a camera.

On first run the MediaPipe Tasks hand landmarker model is downloaded automatically to
`vision/hand_landmarker.task` and cached for later runs. This needs an internet connection
once. Use `--model PATH` to point at a model you downloaded yourself. The model URL is:

```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

---

## Quick start

From the repository root, in four commands:

```powershell
# 1. Install dependencies (once)
.venv\Scripts\python.exe -m pip install -r vision/requirements.txt

# 2. Safe preview: prints angles, writes no state, touches no hardware
.venv\Scripts\python.exe vision/hand_recognition.py --dry-run

# 3. Live hand control: writes robot_state.json and mind/robot_state.json
.venv\Scripts\python.exe vision/hand_recognition.py

# 4. In a second terminal, stream the pose to the Arduino
.venv\Scripts\python.exe servo_controller.py --port COM3 --poll 0.03
```

During calibration, hold one hand relaxed in front of the camera. During control, press `q`
in the camera window to stop. Steps 2 and 4 can be skipped while you are only checking the
state files; step 4 is required only when you want the physical arm to move.

---

## Run

### 1. Dry run (recommended first)

Prints the six angles at 20 Hz without writing any state file or touching the servo bridge:

```powershell
.venv\Scripts\python.exe vision/hand_recognition.py --dry-run
```

A camera window shows the mirrored preview, tracking status, and current pose. Press `q` in
that window to stop.

### 2. Live state-file control

```powershell
.venv\Scripts\python.exe vision/hand_recognition.py
```

This writes atomically to both:

- `robot_state.json` (repo root)
- `mind/robot_state.json`

`servo_controller.py` watches the root file, so start it in another terminal:

```powershell
.venv\Scripts\python.exe servo_controller.py --port COM3 --poll 0.03
```

The `--poll 0.03` matters: the default `0.1` would miss most 50 ms pose updates and look
jerky.

### 3. Typical workflow

1. Run the dry run and confirm the numbers respond in the direction you expect.
2. Run live control **without** the Arduino connected and watch the state files change.
3. Connect the Arduino, keep clear of the arm, and run `servo_controller.py` with a low
   speed first.
4. Increase gains only after you trust the mapping.

---

## Timing for smooth motion

| Stage | Setting | Default |
|---|---|---|
| Camera sampling | webcam frame rate | ~30 FPS / 33 ms |
| Angle smoothing | EMA alpha | `0.25` |
| Deadband | ignore changes below this size | `2.0` degrees; `0.01` for the normalized gripper |
| Pose writes | `--poll` | `0.05` s = 20 Hz |
| Servo file polling | `servo_controller.py --poll` | `0.03` s |
| Hand-loss grace | `--hand-loss-grace` | `0.3` s |
| Calibration | `--calibration-seconds` | `3.0` s |

### Rate limits

| Output | Max speed |
|---|---|
| `base` | 90°/s |
| `joint1` | 60°/s |
| `joint2` | 90°/s |
| `joint3` | 90°/s |
| `gripper_roll` | 120°/s |
| `gripper` | 1.0/s (full closure range per second) |

The controller applies a deadband, then EMA smoothing, then the rate limit on every 50 ms
tick. If the arm feels laggy, raise `--ema`; if it feels jittery, lower `--ema` or raise
`--deadband`.

### Tuning guide

| What you notice | Try this |
|---|---|
| Base turns too far when you move your hand sideways | Lower `--base-span` |
| Base does not turn far enough | Raise `--base-span` |
| Arm cannot reach high or low enough | Raise `--height-span` |
| Arm overshoots vertically | Lower `--height-span` |
| Moving the hand toward the camera pushes the arm too far forward/back | Narrow `--reach-min` / `--reach-max` |
| Wrist pitch is too sensitive | Lower `--pitch-gain` |
| Wrist roll is too sensitive | Lower `--roll-gain` |
| Gripper closes too early or too late | Adjust `--pinch-closed-ratio`, then recalibrate |
| Arm jitters | Lower `--ema`, raise `--deadband`, or improve lighting |
| Arm feels laggy | Raise `--ema` |
| Tracking drops out often | Lower `--min-detection-confidence` and `--min-tracking-confidence`, or raise `--hand-loss-grace` |
| Controls feel reversed left/right | Try `--no-mirror`; the preview is mirrored but the raw coordinates are not |
| IK keeps holding the old pose | Bring the hand back near its calibrated position, or widen the reach envelope |

Change one setting at a time and test with `--dry-run` before using live hardware.

### Hand loss and hand swaps

- If the active hand disappears for less than 0.3 s, tracking continues.
- If it stays gone longer, the arm enters **hold**: all joints stop updating.
- If a different hand becomes the most confident detection, that hand becomes neutral and
  the arm's current pose becomes the new baseline.
- The same auto-recalibration happens when a hand reappears after a hold.

This keeps the grip point continuous when you switch hands.

---

## Advanced: how the target is computed

This section explains the math behind the feature. You do not need it for normal use, but it
helps when tuning or debugging.

### 1. Raw hand measurements

MediaPipe gives 21 normalized landmarks per hand. The controller uses:

- `palm_x`, `palm_y`: mean of the wrist, index MCP, middle MCP, ring MCP, and pinky MCP.
- `size`: pixel-normalized wrist → middle-MCP distance, used as a depth proxy.
- `normal`: 3D palm normal from the knuckle line crossed with the wrist → middle-MCP vector.
- `axis`: approximate forearm axis, wrist → middle MCP.
- `pinch`: thumb-tip/index-tip distance divided by `size`.

All values are stored at calibration as the neutral reference. The arm pose at that moment
is the baseline.

### 2. From palm pose to a Cartesian target

1. **Base angle**:
   `base = baseline base + (palm_x - neutral palm_x) * --base-span`.
2. **Reach**:
   `reach = baseline reach * neutral size / current size`, clamped to `--reach-min` and
   `--reach-max`. A larger hand means the hand is closer, so the target moves inward.
3. **Height**:
   `height = baseline height + (neutral palm_y - current palm_y) * --height-span`. Image
   `y` grows downward, so subtracting reverses it: moving your hand up raises the target.
4. **Cartesian point**:
   `x = reach * cos(base)`, `y = reach * sin(base)`, `z = height`.

The resulting `base` is exactly the `atan2(y, x)` angle of that Cartesian point.

### 3. From palm orientation to wrist angles

- **Pitch** is the signed angle of the palm normal relative to neutral, measured about the
  horizontal image axis, scaled by `--pitch-gain`, added to the baseline `joint3`.
- **Roll** is the signed rotation of the palm normal about the forearm axis relative to
  neutral, scaled by `--roll-gain`, added to the baseline `gripper_roll`.

Because both are offsets from neutral, a level relaxed hand does not twist the wrist.

### 4. Inverse kinematics

The target and wrist angles are passed to:

```python
robot_arm.inverse_kinematics(x, y, z, joint3=pitch, gripper_roll=roll)
```

Both `joint2_up` branches are tried. The first solution that passes
`robot_arm.check_joint_limits(...)` is accepted. If neither branch is reachable or legal,
the previous pose is returned unchanged.

### 5. Gripper and smoothing

- Pinch distance between the calibrated closed ratio and neutral ratio maps from fully
  closed (1.0) to the captured baseline gripper closure.
- Pinching wider than neutral moves the gripper toward fully open (0.0).
- Smoothing is wrap-aware for `base` and `gripper_roll`, linear for the other joints.
- The gripper uses a `0.01` deadband because its range is 0..1; the joint angles keep the
  degree-sized `--deadband` value.
- Every update is deadbanded, EMA-smoothed, rate-limited, and clamped to joint limits before
  it reaches `robot_state.json`.

---

## Command-line options

| Flag | Purpose |
|---|---|
| `--camera N` | Webcam index (default `0`) |
| `--model PATH` | MediaPipe hand model (default `vision/hand_landmarker.task`, auto-downloaded) |
| `--state PATH` | Primary state file (default root `robot_state.json`) |
| `--poll SECONDS` | Pose write interval (default `0.05`) |
| `--ema ALPHA` | Smoothing factor (default `0.25`) |
| `--deadband VALUE` | Minimum change to act on (default `2.0`) |
| `--hand-loss-grace SECONDS` | Drop tolerance before holding (default `0.3`) |
| `--calibration-seconds SECONDS` | Neutral-calibration duration (default `3.0`) |
| `--base-span DEGREES` | Base rotation across full frame width (default `180`) |
| `--height-span MM` | Height travel across full frame height (default `500`) |
| `--reach-min MM`, `--reach-max MM` | Allowed IK reach envelope (default `200`, `950`) |
| `--pitch-gain`, `--roll-gain` | Multipliers for palm pitch and roll (default `1.0`) |
| `--pinch-closed-ratio` | Normalised pinch distance treated as fully closed (default `0.08`) |
| `--min-detection-confidence`, `--min-tracking-confidence` | MediaPipe thresholds (default `0.6`) |
| `--no-mirror` | Do not flip the camera preview horizontally |
| `--no-landmarks` | Hide landmarks, control segments, and labels (on by default) |
| `--show-landmarks` | Accepted for compatibility; landmarks are already on by default |
| `--dry-run` | Print angles instead of writing state files |

---

## Files

| File | Purpose |
|---|---|
| `vision/hand_recognition.py` | Camera loop, calibration, IK mapping, smoothing, state writes |
| `vision/test_hand_recognition.py` | Camera-free unit tests for mapping and smoothing |
| `vision/requirements.txt` | OpenCV and MediaPipe dependencies |
| `vision/hand_landmarker.task` | Auto-downloaded MediaPipe model cache (gitignored) |
| `vision/README.md` | This document |
| `movements/robot_arm.py` | Forward/inverse kinematics and joint-limit checks |
| `robot_contract.py` | Shared joint limits |
| `robot_state.json` | Root state file watched by `servo_controller.py` |
| `mind/robot_state.json` | Mirrored state used by the GUI and brain |

---

## Testing

Run the camera-free tests from the repository root:

```powershell
.venv\Scripts\python.exe vision/test_hand_recognition.py
```

They cover angle helpers, feature extraction, neutral calibration, palm-position mapping,
pitch/roll mapping, pinch mapping, missing-hand hold behaviour, hand-swap rebaselining, rate
limiting, and state validation. No webcam or MediaPipe installation is needed for these
tests.

---

## Safety and limitations

### Before live hardware

1. Run `--dry-run` and confirm the printed joints move in the direction you expect.
2. Clear the workspace around the arm and keep your hands away from its travel volume.
3. Run live control with the Arduino disconnected and watch both state files change.
4. Start `servo_controller.py` with a low speed and one hand clearly visible.
5. Keep the camera window focused so you can press `q` immediately.
6. Be ready to stop `servo_controller.py` separately if the arm moves unexpectedly.

### Limitations

- The preview and the printed angles are the fastest way to verify behavior before motion.
- The controller respects joint limits and rate limits, but it does **not** know about
  obstacles or mechanical calibration. Hardware calibration is still required.
- Apparent hand size is only a depth proxy. Moving your hand toward or away from the camera
  changes the reach target.
- Palm pitch and roll come from MediaPipe's 3D landmarks, which are relative and can be
  noisy. Good lighting and keeping one hand clearly visible help a lot.
- If IK cannot solve a target, the arm holds its previous pose. That is intentional.
- Any editor or GUI holding `robot_state.json` open can briefly block writes; the controller
  retries and falls back to a direct write before failing.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `OpenCV and MediaPipe are required` | Install `vision/requirements.txt` |
| `Could not download the hand model` | Check the internet connection, or pass `--model PATH` to a local `hand_landmarker.task` |
| Model download is impossible offline | Copy a valid `hand_landmarker.task` into `vision/`; it is gitignored and cached |
| `Could not open camera index 0` | Try `--camera 1` or another index |
| No hand detected | Improve lighting, keep one hand in frame, restart to recalibrate |
| Landmarks or labels are missing | Make sure `--no-landmarks` was not passed |
| Controls feel reversed left/right | Try `--no-mirror`; the preview is mirrored but the raw coordinates are not |
| Arm jitters | Lower `--ema`, raise `--deadband`, or improve lighting |
| Arm feels laggy | Raise `--ema` |
| Arm holds still despite hand motion | The IK target may be unreachable; reduce `--base-span`, `--height-span`, or bring the hand closer to its calibrated position |
| Hand swapping causes frequent recalibration | Keep only one hand clearly in frame, or improve lighting so confidence is stable |
| Gripper never fully closes | Lower `--pinch-closed-ratio` or recalibrate with your fingers open |
| Gripper never reaches 1.0 | Recalibrate with fingers open wider than the neutral pinch |
| Servo motion still jerky | Confirm `servo_controller.py --poll 0.03` is running |
| `Could not update robot_state.json: file is locked` | Close the JSON file in any editor/GUI; the controller retries briefly before failing |
| State files do not change | Check that `--dry-run` was not used and that the pose is actually different from the held value |
