# Local pick/place changes

This log records the local-only changes made for possible later porting to
the global GUI, plus a subsequent global geometry rollout (see below). The
initial source changes were confined to `MatlabSim\pick_place_Matlab`;
shared libraries and canonical URDFs were later updated to match.

## 2026-12-06

### Start Simscape before the first sequence

- `follow_dume_pick_place.m` now waits for a bridge message with a new
  `sequence_id` (published as `session_ready` at local GUI startup) rather
  than waiting for **Run sequence**; with `startGui=false` and an existing
  bridge file it proceeds immediately. It configures and starts the live
  model as soon as the local Tk GUI is initialized.
- The initial bridge event supplies a home pose, placeholder ball position,
  tray geometry, and the session ball radius. The existing continuous
  Simulink run then waits for changed bridge poses.
- The first S-function trajectory starts at simulation time zero, allowing
  Simscape to initialize before the follower blocks while waiting for a pose.
- `pick_place_gui.py` chooses and locks the random radius when its controller
  starts, then publishes `session_ready`. `ball_pick_place_demo.py` publishes
  this state after GUI reset. Later sequences reuse that radius because the
  Simscape sphere cannot resize during a run.
- `README.md` documents the startup behavior and radius lifetime.

### Match the local Tk arm/gripper geometry to CAD

Only the local `movements\robot_arm.py` configuration and renderer were
changed. `L1` and `L2` remain 400 and 300 mm. The local base-to-shoulder
height is 150 mm: the CAD's 50 mm base-yaw offset plus the 100 mm L0 segment.
The final local configuration is:

| Parameter | Value | CAD basis |
|---|---:|---|
| Base-link origin to shoulder | 150 mm | 50 mm base-yaw offset + 100 mm L0 |
| Wrist pitch to wrist roll | 150.491 mm | URDF wrist-roll joint offset |
| Wrist roll to finger pivot plane | 161.823 mm | URDF finger-pivot offset |
| Local `L3` (combined to finger pivot plane) | 312.315 mm | Sum of the two offsets |
| Kinematic finger arc length | 91.975 mm | Analytical reach model for FK/IK |
| Kinematic finger curl | 29.288 deg | Fits the CAD 23 mm finger-base radius and 88.021 mm axial extension |
| Total wrist-pitch to fingertip reach | 400.336 mm | Combined link and finger extension |
| Total base-link origin to fingertip reach | 1,250.336 mm | Includes the 150 mm shoulder height |

The Tk renderer now marks the wrist-roll joint between the two portions of
`L3`. It renders the three local CAD finger STL meshes, including their URDF
pivot offsets and the measured servo-to-finger-pivot motion from
`loop_constraints.json`; the former circular tubes are no longer used for the
visible fingers. The normalized bridge closure is now solved against the CAD
mesh and ball radius, with a 2 mm contact preload. The interim `L3=276.25 mm`
trial was superseded; do not port that value.

`ball_pick_place_demo.py`'s module description was corrected to state that
each sequence reuses the GUI session's radius.

### Validation

- All five local bridge protocol tests passed.
- The CAD gripper tests verify first-contact closure for 20, 30, and 40 mm
  ball radii and confirm the Tk renderer draws all 5,148 CAD finger facets.
- A local Python smoke test verified the CAD reach, finger geometry, Close
  pose contact for 20–40 mm balls, FK/IK round-trip, and 3D renderer.
- MATLAB `checkcode`, S-function compilation, and a short session-ready
  Simulink startup smoke test passed.

### Keep the ball attached during transport

- MATLAB derives the ball center and its velocity/acceleration from the same
  interpolated arm-joint trajectory while the bridge phase is `gripper`.
  This prevents the sphere from following separate straight-line interpolation
  between waypoint centers.
- Pick/drop phases continue to use the bridge's world-space ball center.
- Added `pickPlaceAttachedBallKinematics.m` for the local CAD-matched dimensions
  and coordinate conversion. The GUI and bridge protocol remain unchanged.
- MATLAB code analysis, FK/derivative checks, and an isolated 0.1-second
  Simulink smoke test with the attached phase passed.

### Use the desktop pick/place page with MATLAB

- Copied the root `Dum-E.py` desktop app into this local simulation folder.
  The local copy uses the repository's shared libraries but prefers the
  local pick/place GUI and its bridge writer.
- Adapted the copied page to the local controller API, created its local
  state directory, and disabled the hardware-mirroring option.
- The MATLAB runner now launches this desktop app by default. The local
  controller publishes `session_ready` at startup and sequence waypoints
  through the existing JSON bridge; MATLAB remains independent and consumes
  only that bridge.
- Updated the local README with the integrated and independent startup paths.
- All six local bridge/desktop import tests passed. An isolated end-to-end
  smoke test confirmed the copied app publishes `session_ready` and MATLAB
  consumes it in a short Simulink run; the runner passed `checkcode`.

## Existing local-only behavior preserved

These features predate the changes above and remain part of the local
implementation: the robot is mapped into a Z-up world, the tray is horizontal,
and one Simulink run remains live between Tk sequences. The GUI/MATLAB bridge
is the only communication path.

## Global geometry rollout

The shared `movements\robot_arm.py` configuration now uses the CAD-matched
dimensions recorded above: `L0=150 mm`, `L3=312.314590 mm`, and the matching
finger arc (`91.974866 mm`, `29.287923 deg` curl). FK/IK, reach limits, and
global pick/place safe-radius documentation were updated to use those values.
The canonical v2/v3 URDFs also shift only the base visual/collision geometry by
`+0.05 m` CAD Y; joint origins and the local target's separate URDF are not
changed by this rollout.

## Porting notes

- Port the Python geometry constants, CAD finger meshes, servo/pivot lookup,
  and wrist-roll rendering together. The lookup assumes the same URDF linkage
  and `0..59.3 deg` servo range; the `L3=276.25 mm` trial is obsolete.
- Port `session_ready` as a matched protocol change: the GUI must publish it,
  and the MATLAB runner must use its pose, scene, and radius before starting.
- Keep the radius lock aligned across GUI and Simscape for the lifetime of a
  model run. Do not copy the whole local folder over the global project.
