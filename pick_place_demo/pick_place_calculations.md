# Ball pick-and-place calculations

This file explains the geometry used by the shared pick-and-place controller.
It covers:

1. how the ten waypoints are built,
2. how the reachable spawn area is calculated,
3. the difference between the `auto` and `down` J3 modes, and
4. how the gripper roll (`gripper_roll` / `joint4`) is chosen.

The implementation is split across:

- `movements/pick_place.py` — pure sequence and frame calculations,
- `movements/robot_arm.py` — FK, IK, joint limits and roll geometry,
- `pick_place_demo/pick_place_gui.py` — shared map, 3D view and state writes,
- `pick_place_demo/ball_pick_place_demo.py` — thin launcher for the standalone window.

No hardware command is sent unless **Mirror to motors** is enabled. The normal
path writes only `mind/robot_state.json`.

---

## 1. Coordinate and link model

All positions are world millimetres. The base sits at the origin and rotates
around world `+Z`. `L0` is fixed vertical; `joint1`, `joint2` and `joint3` are
relative tilts in the radial/vertical plane.

| Symbol | Value | Meaning |
|---|---:|---|
| `L0` | `150 mm` | Fixed vertical base link; includes the 50 mm CAD base-yaw offset |
| `L1` | `400 mm` | Upper arm |
| `L2` | `300 mm` | Forearm |
| `L3` | `312.315 mm` | Wrist stem through the CAD finger-pivot plane |
| `l_g` | `88.021 mm` | Fixed grip depth from wrist mount to ball centre |
| `tool` | `400.336 mm` | `L3 + l_g`, rigid vector after `joint3` |
| `R_base` | `50 mm` | Base platform radius |
| `R_ball` | `20–40 mm` | Random sphere radius |
| `R_finger` | `5 mm` | Finger tube radius |
| `margin` | `5 mm` | Collision clearance used by the map |

`l_g` comes from the curled-finger arc:

```text
l_g = arc_radius * sin(curl)
    = 88.0214357317039 mm
```

The physical ball centre is `surface_z + R_ball`. The IK **grip target** is
offset `GRIP_SEAT_DEPTH_MM = 6.0 mm` farther along the tool axis so the ball
sits deeper in the palm instead of at the fingertip plane:

```text
ball_centre = (x, y, surface_z + R_ball)
grip_target = ball_centre + 6.0 mm * tool_axis
```

The grip point does **not** move when the fingers open or close; closure only
swings the rigid fingers around the tool axis.

Joint limits used by the solver:

| Joint | Limit |
|---|---|
| `base` | `-180..180 deg` |
| `joint1` | `0..180 deg` |
| `joint2` | `-150..150 deg` |
| `joint3` | `-120..120 deg` |
| `gripper_roll` | `-180..180 deg` |

The radial distance of a target is:

```text
r = sqrt(x² + y²)
```

---

## 2. Spawn and drop zones

### Pick surface

The blue 2D map is an open annulus, not a blue region in the 3D scene.
A map click stores an exact `(x, y)` spawn coordinate. The ball is then shown
at:

```text
z_pick_centre = 0 + R_ball
```

The inner radius keeps the sphere clear of the base platform:

```text
r_inner = max(25, R_base + R_ball_max + margin)
        = 50 + 40 + 5
        = 95 mm
```

The outer radius depends on the selected J3 mode:

| J3 mode | Outer radius | Reason |
|---|---:|---|
| `auto` | `1060 mm` | Limit-checked open-finger annulus (small margin inside ~1066 mm) |
| `down` | `625 mm` | Limit-checked vertical-wrist annulus; far picks hover inward at `500 mm` |

The `auto` value is the round limit-checked boundary used by the planner for
open-finger approaches across ball radii. `down` uses the largest round
vertical-wrist grasp boundary from the same planner assumptions; when a direct
hover is not limit-valid at the shared hover height, the hover is backed off to
`500 mm` and the descent stays vertical in tool orientation.

### Drop tray

The green tray is fixed:

```text
centre = (400, 100) mm
half-size = (70, 60) mm
surface_z = 40 mm
```

A run randomly chooses a drop point with an inset of at least
`R_ball + 5 mm`, so the ball remains inside the tray after release:

```text
x ∈ [400 - 70 + inset, 400 + 70 - inset]
y ∈ [100 - 60 + inset, 100 + 60 - inset]
inset ≥ R_ball + 5
```

The farthest tray corner is `sqrt(470² + 160²) ≈ 496.5 mm`, so the tray is
inside the strict down-mode operating envelope. Random drop points stay well
inside the tray and below the 500 mm down hover-backoff radius.

---

## 3. Shared hover height

Both lifts use the same grasp-point height:

```text
z_hover = max(z_pick_surface, z_drop_surface) + 150
        = max(0, 40) + 150
        = 190 mm
```

Using one height means the swing from the pick side to the drop side never
changes altitude. The physical ball-centre heights are:

```text
z_pick_ball = 0 + R_ball
z_drop_ball = 40 + R_ball
```

The corresponding IK grasp targets are 6 mm deeper along the tool axis
(`GRIP_SEAT_DEPTH_MM`), so the reported waypoint `target.z` is the grip-target
height, not the ball-centre height.

`R_ball` is re-rolled on every `Run sequence`, between `20 mm` and `40 mm`.
The clicked spawn `(x, y)` is preserved; only the drop point and radius are
fresh.

---

## 4. The ten waypoints

`build_sequence()` always returns these ten poses:

| # | Name | Angles | Gripper | Ball |
|---:|---|---|---|---|
| 1 | `Home` | remembered Home pose | `0.5` | at pick |
| 2 | `Hover-pick` | solved hover pose | `0.0` open | at pick |
| 3 | `Descend` | solved pick grasp | `0.0` open | at pick |
| 4 | `Close` | same pick grasp | `closure(R_ball)` | attached |
| 5 | `Lift` | solved pick hover | closed | attached |
| 6 | `Hover-drop` | solved drop hover | closed | attached |
| 7 | `Descend` | solved drop grasp | closed | attached |
| 8 | `Open` | same drop grasp | `0.0` open | at drop |
| 9 | `Lift` | solved drop hover | `0.0` open | at drop |
| 10 | `Home` | remembered Home pose | `0.5` | at drop |

In `down` mode, the `Hover-pick` and `Lift` poses for a far spawn sit at the
inward hover radius rather than directly above the ball. The `Descend`/`Close`
pose is still the exact ball centre.

Closure is normalized:

```text
0 = fully open
1 = fingers meet on the tool axis
```

The grasp closure is not usually `1`. It stops at first contact:

```text
closure = closure_for_ball_radius(R_ball, config)
```

This keeps the finger tubes tangent to the sphere instead of driving them
through it.

Every waypoint writes exactly these six keys:

```text
base, joint1, joint2, joint3, gripper_roll, gripper
```

No command JSON key changes between modes.

---

## 5. J3 mode `auto`

`auto` is the default. For each zone it performs this search:

1. Try `joint3="down"` at the exact `(x, y)` for both hover and grasp.
2. If both down poses are limit-valid, use them.
3. Otherwise solve the grasp with the free wrist (`joint3="auto"`).
4. If the free-wrist tool axis is tilted, move the hover XY backwards along
   that axis until the arm reaches `z_hover`:

   ```text
   distance = (z_hover - z_grasp) / (-axis_z)
   hover_x  = grasp_x - axis_x * distance
   hover_y  = grasp_y - axis_y * distance
   ```

   This keeps the open fingers outside the ball until `Close`.
5. Solve the hover pose at that backed-off XY point.

`auto` uses the `95–1060 mm` annulus. It prefers a vertical approach wherever
the arm can make one, but falls back to the free wrist near the outer edge.

---

## 6. J3 mode `down`

`down` is opt-in via the **J3 mode** selector. It never falls back to the free
wrist. It requires:

```text
joint1 + joint2 + joint3 = -90 deg
```

That means `L3` and the grip depth point straight down. The rigid tool vector
is removed from the 3D target, leaving a two-link problem:

```text
tool = L3 + l_g = 312.314590 + 88.021436 = 400.336026 mm
h_eff = z - L0 - tool * sin(-90 deg)
      = z - 150 + 400.336026
      = z + 250.336026

d = sqrt(r² + h_eff²)
```

The two-link section has `L1 + L2 = 700 mm`, so geometry alone would give:

```text
r_max_geometry = sqrt(700² - h_eff²)
```

At hover (`z = 190 mm`):

```text
h_eff = 190 + 250.336 = 440.336 mm
r_max_geometry = sqrt(700² - 440.336²) ≈ 544.155 mm
```

The tighter limit is `joint3 >= -120 deg`, giving a limit-valid hover radius
of `534.953 mm`. Solving the down constraint at representative radii gives:

| Radius | `joint1` | `joint2` | `joint3` | Valid |
|---:|---:|---:|---:|:---|
| `400 mm` | `74.8 deg` | `-64.3 deg` | `-100.4 deg` | yes |
| `500 mm` | `56.8 deg` | `-36.1 deg` | `-110.6 deg` | yes |
| `534.953 mm` | `46.5 deg` | `-16.5 deg` | `-120.0 deg` | exact limit |
| `540 mm` | — | — | below `-120 deg` | no |

Lower targets have more radial reach because less of the `700 mm` span is
spent vertically:

| Target height | `h_eff` | Exact max radius | Span at limit | `joint3` |
|---:|---:|---:|---:|---:|
| `z = 0 mm` | `250.336 mm` | `653.71 mm` | `700.00 mm` | `-110.95 deg` |
| `z = 20 mm` | `270.336 mm` | `645.69 mm` | `700.00 mm` | `-112.72 deg` |
| `z = 40 mm` | `290.336 mm` | `636.95 mm` | `700.00 mm` | `-114.50 deg` |
| `z = 60 mm` | `310.336 mm` | `627.45 mm` | `700.00 mm` | `-116.32 deg` |
| `z = 80 mm` | `330.336 mm` | `617.15 mm` | `700.00 mm` | `-118.16 deg` |
| `z = 190 mm` | `440.336 mm` | `534.95 mm` | `687.71 mm` | `-120.00 deg` |

The shared hover height is still `190 mm`, so a direct hover above a far spawn
would be impossible. The down-mode **envelope hover** solves this:

1. Keep the grasp at the exact clicked `(x, y)`.
2. If its radius exceeds `DOWN_HOVER_RADIUS_MM = 500 mm`, scale the hover XY
   inward along the same azimuth:

   ```text
   scale = 500 / sqrt(x² + y²)
   hover_xy = (x * scale, y * scale)
   ```

3. Solve both hover and grasp with `joint3="down"`.
4. Interpolate between them. Since both endpoints satisfy
   `joint1 + joint2 + joint3 = -90 deg`, every intermediate frame does too, and
   the tool stays vertical. The path is diagonal inward-to-outward rather than
   straight down.

The drop tray is already inside `500 mm`, so the drop side keeps its normal
direct hover and descent. Therefore:

```text
exact grasp limit, largest ball = 636.9498 mm (geometry)
configured down-mode outer radius = 625 mm
hover backoff radius              = 500 mm
inner clearance radius            = 95 mm
```

The `700 mm` sum of `L1` and `L2` is the maximum two-link **span**, not the
ground-plane radius. At grasp height the down pose uses essentially all of it;
at hover height part of that span must point upward, so the radial radius is
smaller.

The 625 mm down cap is the round limit-checked grasp boundary used by code.
Direct down hover is more restrictive at the shared hover height, so far down
picks hover at `500 mm` and then descend diagonally to the exact clicked grasp
while keeping the tool vertical. The auto cap is the larger 1060 mm free-wrist
annulus used by the planner.

---

## 7. Choosing the gripper roll

`roll="world"` is the default. Its goal is to keep one physical finger pointing
in the same world direction even though the tool axis changes between hover,
grasp, pick and drop.

### Step 1 — world reference

At Home, finger 0 has a world direction:

```text
R = finger_zero_direction(home_angles, config)
```

If Home has a remembered roll, `R` includes it. That is why Home keeps its
saved roll.

### Step 2 — target zero-roll frame

For the solved target pose with `gripper_roll = 0`, compute:

```text
a = tool axis (unit vector)
u0 = zero-roll radial reference
v0 = a × u0
```

`u0` and `v0` form the finger frame perpendicular to the tool axis.

### Step 3 — project the reference

The world reference may not lie exactly in that plane, so project it:

```text
p = R - (R · a) a
p = p / |p|
```

If `R` is almost parallel to `a`, the code falls back to other world axes.

### Step 4 — raw roll

The roll that maps `u0` onto `p` is:

```text
raw = atan2(p · v0, p · u0)
```

wrapped to `-180..180 deg`.

### Step 5 — symmetry and shortest path

A gripper with `n` identical fingers gives `n` equivalent commands:

```text
3 fingers: raw + 0 deg, raw + 120 deg, raw + 240 deg
2 fingers: raw + 0 deg, raw + 180 deg
```

The controller picks the candidate closest to the current roll:

```text
roll_command = min(
    wrap(raw + 360*k/n),
    key=lambda value: abs(wrap(value - current_roll))
)
```

For the pick zone, `current_roll` is the Home roll. For the drop zone it is
the roll just commanded for the pick zone. The chosen roll is held through
that zone's hover and grasp poses, and `interpolate_joints()` animates it as
`gripper_roll`.

A numeric roll, such as `roll=30`, bypasses this calculation entirely.

---

## 8. Why the tool does not twist

IK solves position from `L0/L1/L2/L3/l_g`. Roll does not move the grip point,
so adding a roll command does not change `(x, y, z)`. It only rotates the
fingers around the tool axis. Because `world_aligned_roll()` chooses among
symmetry-equivalent angles, the physical finger layout is unchanged while the
numeric `gripper_roll` may jump by `120 deg` (3 fingers) or `180 deg`
(2 fingers).

That jump is intentional: it is the shortest equivalent command. The renderer
and state writer animate the commanded roll, not an uncommanded twist.

---

## 9. Animation timing

`build_frames()` emits `frames_per_move - 1` eased samples for each of the nine
moves. The six-key state write lands on each waypoint's arrival frame; the
following hold/dwell frames carry `pose=None` and do not write again:

```text
frames = 1 + 10 * dwell_frames + 9 * (frames_per_move - 1)
```

| Run | Frames/move | Dwell/waypoint | Frames | Ideal 16 ms time |
|---|---:|---:|---:|---:|
| Previous fast setting | 12 | 1 | 110 | ~1.8 s |
| Previous balanced setting | 24 | 2 | 228 | ~3.6 s |
| Shared interpolation, mirror off | 60 | 2 | 552 | ~8.8 s |
| Shared interpolation, mirror on | 60 | 12 | 652 | ~10.4 s |

The controller uses the same wall-clock pacing as the main visualization. It
computes the due frame from elapsed time and draws only that frame. If a redraw
takes longer than 16 ms, stale frames are skipped and the next timer targets the
next absolute tick instead of stacking another full interval. Every skipped
frame is still walked for its state write, so all ten waypoint writes remain in
order.

---

## 10. Verification

From the project root:

```bash
python -m unittest discover -s movements -p 'test_*.py'
python -m unittest discover -s pick_place_demo -p '*_test.py'
python -m unittest discover -s mind -p 'test_*.py'
python -m unittest discover -s . -p 'test_*.py'
python -m compileall -q Dum-E.py Dum-E-2finger.py movements pick_place_demo mind
git diff --check
```

The pick-place tests check:

- ten-waypoint order and phases,
- shared hover height,
- exact six-key state writes,
- shared 60-frame counts (552 fast, 652 mirrored) and wall-clock frame skipping,
- spawn XY preservation and drop/radius reroll on `Run sequence`,
- `auto` and `down` annulus sizes and collision-clear down-mode trajectories,
- inward hover backoff and exact far grasp in down mode,
- strict `joint1 + joint2 + joint3 = -90 deg` in down mode,
- 3-finger and 2-finger ball clearance,
- mode switching and map/boundary redraws.
