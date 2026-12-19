# Pick/place MATLAB simulation

This folder contains a local copy of the pick/place Tk GUI and its planner,
plus the Simscape runner. The GUI publishes sequence events to
`pick_place_bridge.json` in this folder. It also maintains local state files
(`robot_state.json`, `mind/robot_state.json`, and `mind/robot_command.json`)
under this folder, but it does not write the repository-root
`D:\Dum-E\robot_state.json` or control hardware. Shared kinematics and state
utilities are imported read-only from the repository.

Start MATLAB here and run:

```matlab
follow_dume_pick_place
```

The runner launches the copied local `Dum-E.py` desktop app by default. Its
local pick/place controller publishes the session-ready bridge state during
startup, so MATLAB starts Simscape without waiting for **Run sequence**. Open
the **Pick & place** page and press **Run sequence**; the controller sends
waypoint events through `pick_place_bridge.json` and does not communicate
directly with MATLAB. MATLAB follows those events in one continuous Simulink
run and waits at sequence boundaries for the next Tk command.

To start the desktop app independently, run `Dum-E.py` with the project
virtual-environment Python, then run `follow_dume_pick_place(false)` in
MATLAB. The local copy uses local state files and disables hardware mirroring.
The standalone local GUI is also available as
`pick_place_demo\ball_pick_place_demo.py`. The GUI selects and publishes the
session ball radius at startup; later sequences reuse it because Simscape
solid geometry cannot resize while running. Restart the MATLAB runner and GUI
to choose a new radius. Press Ctrl+C in MATLAB to stop the live run.

The standalone local GUI can also be started from PowerShell:

```powershell
& 'D:\Dum-E\.venv\Scripts\python.exe' `
  'D:\Dum-E\MatlabSim\pick_place_Matlab\Dum-E.py'
```

Protocol version 1 sends six joint values (degrees, except normalized gripper
closure), waypoint and sequence IDs, ball radius and center, spawn center, and
destination geometry. GUI coordinates are millimetres in an XYZ-up frame.
The live robot's CAD root is rotated into a Z-up world frame, so GUI X/Y/Z map
directly to Simscape X/Y/Z and the base's zero-yaw reach aligns with +X. Ball
motion follows the interpolated gripper forward kinematics while its bridge
phase is `gripper`; otherwise it remains at the published pick or drop center.
The model includes a sphere and the destination tray for visualization.
Contact dynamics are not enabled.

The copied v2 CAD inertias remain preliminary estimates. This simulation is
visual/kinematic and is not for hardware control or validated dynamic results.
