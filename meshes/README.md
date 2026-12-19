# `meshes/` — STL mesh assets

Binary STL meshes used by the URDF/Simscape/rendering workflows.

## Contents

The files include base/link meshes (`base_link.stl`, `l0_1.stl`, `l1_1.stl`, `l2_1.stl`, `l3_*.stl`) and gripper component meshes (`gripper_*`). 

These are geometry assets referenced by simulation/CAD export pipelines; they are not edited by the Python runtime. Treat them as generated/exported binary artifacts and update them via the CAD/export workflow when the mechanical design changes.
