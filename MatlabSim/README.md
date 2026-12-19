# `MatlabSim/` — Simscape/Simulink simulation assets

MATLAB/Simulink artifacts for visualizing and following Dum-E poses.

## Contents

| Path | Purpose |
|---|---|
| `dum_e_v2/` | v2 Simscape export/import assets (`.urdf`, generated `.slx`, meshes, loop constraints, import/follow scripts). |
| `dum_e_v3/` | v3 Simscape export/import assets (newer CAD/URDF/constraints and generated models). |
| `pick_place_Matlab/` | Local MATLAB pick-and-place runner and a local copy of the pick/place GUI/planner used for Simscape-driven demos. |

## Typical usage

- Open MATLAB with the relevant subfolder as current folder.
- Use the folder's `follow_dume_*.m` / README instructions to rebuild or load the generated Simscape model.
- `sim_dume.m` (repo root) and bridge JSON files are used for live pose following depending on the workflow.

## Notes

- Generated Simulink/SLX files and CAD-derived inertias are included for simulation workflows; inertia values are preliminary unless explicitly validated.
- The pick/place MATLAB subproject keeps a local bridge/state workflow to avoid commanding real hardware.
