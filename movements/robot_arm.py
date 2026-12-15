"""
DUM-E: 5-DOF Robot Arm — Kinematics Core and 3D Visualization.

Implements the mathematical core of a 5-DOF arm plus a matplotlib 3D
visualisation and a text CLI. A tkinter desktop UI lives in
``robot_arm_gui.py``. Deliberately not implemented here: Arduino, ESP32,
serial, servos, camera, vision, speech, LLM/AI, web, databases, or advanced
motion planning.

All angles are internally radians; public functions take and report degrees.
The physical chain is::

    base -> fixed vertical L0 -> joint1 -> L1 -> joint2 -> L2 -> joint3
         -> L3 -> gripper_mount -> fingers

The local CAD match places the shoulder 150 mm above the base-link origin:
the 50 mm base-yaw offset plus the 100 mm L0 segment. The base yaw rotates
the radial-Z arm around +Z but cannot tilt L0. joint1 tilts L1, joint2 tilts
L2 relative to L1, and joint3 tilts L3 relative to L2.
The grip point is the on-axis centroid of the three fingertips, so forward
and inverse kinematics target the object centre.
The fifth joint, joint4 (formerly gripper_roll), rotates the finger layout
around the tool axis without changing the grip-point position.  Zero roll is
arm-aligned: its reference is the arm plane's normal (radial x world-up), which
follows base yaw and stays stable when the tool points straight down.  No twist
appears unless joint4 is explicitly commanded.

The radial projection is signed. A folded arm can project behind the base,
in which case an IK solution may return a base azimuth shifted by 180 degrees.
The two-link radial-Z solve uses the effective forearm formed from L2, L3,
and the fingertip grip depth. Reach bounds are measured from joint1, not the
world origin. Joint limits are checked separately from geometric reachability.
"""

from __future__ import annotations

import math
import struct
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Sequence, Tuple, cast

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.robot_contract import JOINT_LIMITS
from gui.view_limits import (
    GRID_STEP_MM,
    VIZ_ANIM_FRAMES,
    VIZ_ANIM_FRAME_MS,
    box_aspect_for_limits,
    grid_ticks as _world_grid_ticks,
)

# =====================================================================
# 2. ROBOT CONFIGURATION  (the single place robot dimensions live)
# =====================================================================

# Root/base origin to shoulder height in millimetres, including the CAD yaw offset.
L0: float = 150.0
L1: float = 400.0
L2: float = 300.0
# Local CAD offsets: wrist pitch -> roll joint -> finger pivot plane.
L3_PITCH_TO_ROLL_MM: float = 150.491214
L3_ROLL_TO_FINGER_BASE_MM: float = 161.823376
L3: float = L3_PITCH_TO_ROLL_MM + L3_ROLL_TO_FINGER_BASE_MM

# Legacy/home wrist value; live FK/IK use the commandable joint3 angle.
WRIST_STEM_ANGLE: float = -60.0

# Absolute stem orientation used by the ``joint3="down"`` IK mode: the L3 stem
# plus the gripper grip depth points straight down in the WORLD frame, so
# ``joint1 + joint2 + joint3 == STEM_DOWN_ANGLE_DEG`` for any reachable pose.
# This is a different thing from WRIST_STEM_ANGLE, which is a wrist angle
# RELATIVE to L2.
STEM_DOWN_ANGLE_DEG: float = -90.0

# Simulated 3-finger gripper (kinematic end-effector, visual + reachable).
GRIPPER_FINGERS: int = 3        # number of fingers (3 = tripod, 120 deg apart)
# Analytical finger approximation for the FK/IK reach model; the Tk view uses
# the actual local CAD STL meshes.
FINGER_LENGTH: float = 91.974866  # centreline arc length [mm]
FINGER_OPENING_DEG: float = 30.0  # how far the whole finger swings off the tool axis [deg]
# A finger is one RIGID curved bar (a talon), not a straight segment and not a
# hinged chain: its curvature never changes, and the gripper value only swings
# the whole piece about its base.  FINGER_CURL_DEG is how far it curls inward.
FINGER_CURL_DEG: float = 29.287923
# Normalized closure: 0 = fully open, 1 = closed (tips meet on the tool axis).
GRIPPER_OPENING: float = 0.0

# Fixed world direction used when a pose asks for world-aligned finger roll.
WORLD_ROLL_REFERENCE: Tuple[float, float, float] = (1.0, 0.0, 0.0)

# Finger base ring radius.  The three fingers sit on a circle around the tool
# axis rather than sharing one point, which is what lets a curled finger close
# onto the axis instead of through it.
#   R_arc  = FINGER_LENGTH / radians(FINGER_CURL_DEG)
#   R_base = R_arc * (1 - cos(FINGER_CURL_DEG))
FINGER_ARC_RADIUS: float = FINGER_LENGTH / math.radians(FINGER_CURL_DEG)
FINGER_BASE_RADIUS: float = FINGER_ARC_RADIUS * (1.0 - math.cos(math.radians(FINGER_CURL_DEG)))

# On-axis grip depth.  This is deliberately a CONSTANT: the grasp point is the
# object centre, which does not move when the fingers swing.  Deriving it from
# the finger angle instead (as l_g = finger_length*cos(spread) once did) leaked
# the opening into the kinematic chain, so the same target solved to different
# joints at different openings.  Value = R_arc * sin(FINGER_CURL_DEG), i.e. the
# depth at which the tips meet the axis when closed.
GRIP_DEPTH: float = FINGER_ARC_RADIUS * math.sin(math.radians(FINGER_CURL_DEG))

# Joint limits measured in DEGREES.  These are configuration parameters,
# independent of the kinematics math, and may change when the physical
# arm is built.  Ranges are inclusive on both ends.
#
#   base:     (-180, 180)    full servo yaw range.
#   joint1:   (0, 180)       shoulder angle in the radial-Z plane: 0 = outward
#                            horizontal, 90 = straight up, 180 = inward
#                            horizontal.
#   joint2:   (-150, 150)    relative angle of link 2 w.r.t. link 1.
#                            NOTE: the up/down IK branch is selected by the
#                            sign of (joint2 + delta_g), not by the raw sign
#                            of joint2 (see the module docstring).  Targets
#                            close to the base still push |joint2| toward
#                            ~150 deg, so the elbow limit is the binding
#                            constraint on the inner part of the workspace.
#   joint3:   (-120, 120)    relative angle of link 3 (wrist stem L3) w.r.t. link 2.
#                            This is the wrist angle between the forearm and the
#                            stem L3. The public IK default is -60 deg; the legacy
#                            WRIST_STEM_ANGLE value is not baked into FK or IK.
#                            The physical joint3 rotates L3 around the same axis
#                            as joint2 (the radial-Z plane).
# Numerical tolerances.
POSITION_TOLERANCE_MM: float = 0.1    # FK -> IK -> FK Cartesian tolerance
ANGLE_TOLERANCE_RAD: float = 1e-6     # angle-reconstruction tolerance
REACH_EPSILON_MM: float = 1e-9        # boundary slack for d in [min,max]
MIN_D_SHARE_LIMIT: float = 1e-9       # guard: d^2 division, near-base axis

# =====================================================================
# 3. DATA STRUCTURES
# =====================================================================


@dataclass(frozen=True)
class RobotConfig:
    """All physical/kinematic parameters of the arm.

    Configurable parameters are centralised here; functions take a
    ``RobotConfig`` rather than hard-coding the dimensions.
    """

    l0: float = L0
    l1: float = L1
    l2: float = L2
    l3: float = L3
    wrist_stem_angle: float = WRIST_STEM_ANGLE
    gripper_fingers: int = GRIPPER_FINGERS
    finger_length: float = FINGER_LENGTH
    finger_opening_deg: float = FINGER_OPENING_DEG
    finger_curl_deg: float = FINGER_CURL_DEG
    gripper_opening: float = GRIPPER_OPENING
    joint_limits: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {k: v for k, v in JOINT_LIMITS.items()}
    )

    # Legacy Dum-E names, kept as read-only aliases so callers written against
    # the original single-file app can share this config object unchanged.
    @property
    def finger_count(self) -> int:
        return self.gripper_fingers

    @property
    def finger_spread(self) -> float:
        return self.finger_opening_deg

    @property
    def finger_curl(self) -> float:
        return self.finger_curl_deg


DEFAULT_CONFIG: RobotConfig = RobotConfig()


@dataclass(frozen=True)
class CartesianPoint:
    """A cartesian position in the base frame, millimetres."""

    x: float
    y: float
    z: float

    def coords(self) -> Tuple[float, float, float]:
        """Return (x, y, z) as a plain tuple."""
        return (self.x, self.y, self.z)


@dataclass(frozen=True)
class JointAngles:
    """Joint angles.  Public API reports DEGREES (see conversions)."""

    theta_base: float       # rotation about +Z                       [deg]
    joint1: float           # link 1 in the radial-Z plane            [deg]
    joint2: float           # link 2 relative to link 1               [deg]
    joint3: float           # link 3 relative to link 2               [deg]
    joint4: float = 0.0     # wrist/tool roll about the tool axis      [deg]

    @property
    def gripper_roll(self) -> float:
        """Backward-compatible name for the joint4 roll angle."""
        return self.joint4


# Animation start pose: the default arm pitch, with the library's base-0 yaw.
# The app's home pose uses the same joint angles with a 90-degree base.
HOME_ANGLES = JointAngles(0.0, 120.0, -105.0, -75.0)


@dataclass(frozen=True)
class FingerGripper:
    """Full gripper geometry for one pose (base-frame mm; axis is unit).

    ``finger_paths`` holds each rigid finger's centreline as a polyline from
    base to tip, so the claw can be drawn as a curve rather than a straight
    segment; ``fingertips`` is simply the last point of each path.  ``grip_point``
    is the on-axis grasp centre and is the point IK aims at.  ``opening`` is the
    normalized closure (0 = open, 1 = closed).  The ``wrist`` property remains
    an alias for the gripper mount for older callers.
    """

    joint1: CartesianPoint
    joint2: CartesianPoint
    joint3: CartesianPoint
    gripper_mount: CartesianPoint
    axis: Tuple[float, float, float]
    spread: float
    fingertips: Tuple[CartesianPoint, ...]
    grip_point: CartesianPoint
    opening: float
    finger_paths: Tuple[Tuple[CartesianPoint, ...], ...] = ()
    gripper_roll: float = 0.0

    @property
    def joint4(self) -> float:
        """The wrist/tool roll angle, named as a joint."""
        return self.gripper_roll

    @property
    def wrist(self) -> CartesianPoint:
        return self.joint3

    @property
    def shoulder(self) -> CartesianPoint:
        return self.joint1

    @property
    def elbow(self) -> CartesianPoint:
        return self.joint2


# =====================================================================
# 4. MATHEMATICAL UTILITY FUNCTIONS
# =====================================================================


def _to_rad(deg: float) -> float:
    return math.radians(deg)


def _to_deg(rad: float) -> float:
    return math.degrees(rad)


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp *value* into [lo, hi] to absorb floating-point noise."""
    return max(lo, min(hi, value))


def _wrap_angle(rad: float) -> float:
    """Wrap an angle to (-math.pi, math.pi]."""
    return math.atan2(math.sin(rad), math.cos(rad))


def _check_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"Numerically invalid input: {name}={value!r} is not finite.")


def _forearm_parameters(config: RobotConfig, axis_len: float) -> Tuple[float, float]:
    """Effective forearm (m, delta) for a rigid tool-axis extension.

    Any extension along the tool axis (stem L3, or L3 + finger grip depth)
    collapses to ``m*e^(i*(ts+te+delta))`` with ``phi`` the fixed
    ``wrist_stem_angle``, letting the IK solve a plain 2-link arm
    ``(L1, m)`` at angles ``(joint1, te + delta)``.
    """
    phi = math.radians(config.wrist_stem_angle)
    real = config.l2 + axis_len * math.cos(phi)
    imag = axis_len * math.sin(phi)
    m = math.hypot(real, imag)
    delta = math.atan2(imag, real)
    return m, delta


def _grip_parameters(config: RobotConfig, opening: float | None = None) -> Tuple[float, float]:
    """Effective forearm (m_g, delta_g) for the GRIP POINT, adding the on-axis
    grip depth plus the stem:
    ``L2 + (L3 + l_g)*e^(i*phi) = m_g*e^(i*delta_g)``.

    ``l_g`` comes from :func:`_grip_depth` and is a CONSTANT, so this is
    independent of ``opening``; the argument is kept for API stability.
    """
    _, _, l_g, _ = _gripper_pose_params(config, opening)
    return _forearm_parameters(config, config.l3 + l_g)


FINGER_PATH_SAMPLES: int = 12

# Legacy analytic finger thickness; the local CAD configuration uses STL
# surfaces for closure/contact calculations.
FINGER_RADIUS_MM: float = 5.0
# A small preload makes exact tangency visibly register as contact in the 3D view.
# This is a CAD-surface penetration target (mm), not limited by finger radius.
FINGER_CONTACT_OVERLAP_MM: float = 6.0

# The local CAD linkage is driven by a 0..59.3 degree servo input.  The
# following samples were solved from dum_e_v2_mk16.urdf and
# loop_constraints.json, and map that servo angle to the first finger pivot.
CAD_GRIPPER_CLOSED_DEG: float = 59.3
_CAD_SERVO_TO_FINGER_DEG = (
    (0.0, 0.0), (2.0, 0.9296), (5.0, 2.3584), (10.0, 4.8162),
    (15.0, 7.3468), (20.0, 9.9268), (25.0, 12.5351), (30.0, 15.1536),
    (35.0, 17.7662), (40.0, 20.3588), (45.0, 22.9195), (50.0, 25.4379),
    (55.0, 27.9054), (59.3, 29.9812),
)
_CAD_FINGER_SIGNS = (1.0, -1.0, -1.0)
_CAD_FINGER1_AZIMUTH_DEG = -30.0

# Visual solidity. Links are capped shaded tubes; the gripper uses its CAD STL
# facets. Hardware and the drop zone are opaque; only the guide grid is
# translucent because it is a guide, not hardware.
LINK_RADIUS_MM: float = 12.0
LINK_TUBE_SIDES: int = 12
FINGER_TUBE_SIDES: int = 12
PALM_RADIUS_MM: float = 8.0
# Poly3DCollection(shade=True) needs a non-empty, non-degenerate polygon at
# construction time.  The first draw replaces it with the real solid geometry.
_SOLID_PLACEHOLDER_VERTS = (
    ((0.0, 0.0, 0.0), (1e-6, 0.0, 0.0),
     (1e-6, 1e-6, 0.0), (0.0, 1e-6, 0.0)),
)


@dataclass(frozen=True)
class _CadFingerMesh:
    triangles_mm: np.ndarray
    pivot_mm: np.ndarray
    joint_rotation: np.ndarray
    joint_axis: np.ndarray


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = (float(value) for value in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        (
            (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr),
        ),
        dtype=float,
    )


def _origin_xyz_rpy(element: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    origin = element.find("origin")
    if origin is None:
        return np.zeros(3), np.zeros(3)
    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    return xyz, rpy


def _load_cad_finger_meshes() -> tuple[_CadFingerMesh, ...]:
    model_dir = Path(__file__).resolve().parent.parent
    robot = ET.parse(model_dir / "dum_e_v2_mk16.urdf").getroot()
    links = {element.get("name"): element for element in robot.findall("link")}
    joints = {element.get("name"): element for element in robot.findall("joint")}
    facet_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("vertices", "<f4", (3, 3)),
            ("attribute", "<u2"),
        ]
    )
    meshes = []
    for index in range(1, 4):
        link = links[f"gripper_finger_{index}_1"]
        joint = joints[f"gripper_finger_{index}_pivot_joint"]
        mesh = link.find("visual/geometry/mesh")
        if mesh is None:
            raise ValueError(f"CAD finger {index} has no visual mesh.")
        mesh_path = model_dir / mesh.get("filename", "")
        data = mesh_path.read_bytes()
        if len(data) < 84:
            raise ValueError(f"CAD finger mesh is not a binary STL: {mesh_path}")
        facet_count = struct.unpack_from("<I", data, 80)[0]
        if len(data) != 84 + 50 * facet_count:
            raise ValueError(f"CAD finger mesh has an invalid STL size: {mesh_path}")
        facets = np.frombuffer(
            data, dtype=facet_dtype, count=facet_count, offset=84
        )
        scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        visual_xyz, visual_rpy = _origin_xyz_rpy(link.find("visual"))
        joint_xyz, joint_rpy = _origin_xyz_rpy(joint)
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        axis /= np.linalg.norm(axis)
        triangles = facets["vertices"].astype(float) * scale
        triangles = (
            triangles @ _rpy_matrix(visual_rpy).T + visual_xyz
        ) * 1000.0
        meshes.append(
            _CadFingerMesh(
                triangles_mm=triangles,
                pivot_mm=joint_xyz * 1000.0,
                joint_rotation=_rpy_matrix(joint_rpy),
                joint_axis=axis,
            )
        )
    return tuple(meshes)


_CAD_FINGER_MESHES = _load_cad_finger_meshes()


def _load_cad_link_triangles(link_name: str) -> np.ndarray:
    """Load a link visual mesh as triangles in that link's local frame (mm)."""
    model_dir = Path(__file__).resolve().parent.parent
    robot = ET.parse(model_dir / "dum_e_v2_mk16.urdf").getroot()
    links = {element.get("name"): element for element in robot.findall("link")}
    link = links[link_name]
    mesh = link.find("visual/geometry/mesh")
    if mesh is None:
        raise ValueError(f"CAD link {link_name} has no visual mesh.")
    mesh_path = model_dir / mesh.get("filename", "")
    data = mesh_path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"CAD mesh is not a binary STL: {mesh_path}")
    facet_count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * facet_count:
        raise ValueError(f"CAD mesh has an invalid STL size: {mesh_path}")
    facet_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("vertices", "<f4", (3, 3)),
            ("attribute", "<u2"),
        ]
    )
    facets = np.frombuffer(data, dtype=facet_dtype, count=facet_count, offset=84)
    scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
    visual_xyz, visual_rpy = _origin_xyz_rpy(link.find("visual"))
    triangles = facets["vertices"].astype(float) * scale
    triangles = (triangles @ _rpy_matrix(visual_rpy).T + visual_xyz) * 1000.0
    return triangles


def _cad_finger_pivot_angle(closure: float) -> float:
    servo_deg = closure * CAD_GRIPPER_CLOSED_DEG
    servo_samples = [sample[0] for sample in _CAD_SERVO_TO_FINGER_DEG]
    pivot_samples = [sample[1] for sample in _CAD_SERVO_TO_FINGER_DEG]
    return float(np.interp(servo_deg, servo_samples, pivot_samples))


def _axis_rotation(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    x, y, z = (float(value) for value in axis)
    cross = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    return np.eye(3) + math.sin(angle_rad) * cross + (
        1.0 - math.cos(angle_rad)
    ) * (cross @ cross)


def _cad_finger_triangles_local(closure: float) -> tuple[np.ndarray, ...]:
    if not 0.0 <= closure <= 1.0:
        raise ValueError(f"gripper closure must be in [0, 1]; got {closure!r}.")
    pivot_angle = math.radians(_cad_finger_pivot_angle(closure))
    pivot_plane = np.array((0.0, L3_ROLL_TO_FINGER_BASE_MM, 0.0))
    triangles = []
    for index, mesh in enumerate(_CAD_FINGER_MESHES):
        rotation = (
            mesh.joint_rotation
            @ _axis_rotation(
                mesh.joint_axis, pivot_angle * _CAD_FINGER_SIGNS[index]
            )
        )
        placed = mesh.triangles_mm @ rotation.T + mesh.pivot_mm
        triangles.append(placed - pivot_plane)
    return tuple(triangles)


def _point_triangle_distance(
    point: np.ndarray, triangles: np.ndarray
) -> float:
    """Shortest distance from a point to a triangle mesh, in millimetres."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b - a, c - a, point - a
    normal = np.cross(ab, ac)
    normal_sq = np.einsum("ij,ij->i", normal, normal)
    valid = normal_sq > 1e-12
    projected = point - (
        np.einsum("ij,ij->i", ap, normal)
        / np.maximum(normal_sq, 1e-12)
    )[:, None] * normal
    v2 = projected - a
    d00 = np.einsum("ij,ij->i", ab, ab)
    d01 = np.einsum("ij,ij->i", ab, ac)
    d11 = np.einsum("ij,ij->i", ac, ac)
    d20 = np.einsum("ij,ij->i", v2, ab)
    d21 = np.einsum("ij,ij->i", v2, ac)
    denominator = d00 * d11 - d01 * d01
    u = (d11 * d20 - d01 * d21) / np.maximum(denominator, 1e-12)
    v = (d00 * d21 - d01 * d20) / np.maximum(denominator, 1e-12)
    inside = valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
    plane_distance = np.abs(
        np.einsum("ij,ij->i", ap, normal)
    ) / np.sqrt(np.maximum(normal_sq, 1e-12))

    def segment_distance(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        direction = end - start
        parameter = np.einsum(
            "ij,ij->i", point - start, direction
        ) / np.maximum(np.einsum("ij,ij->i", direction, direction), 1e-12)
        closest = start + np.clip(parameter, 0.0, 1.0)[:, None] * direction
        return np.linalg.norm(point - closest, axis=1)

    edge_distance = np.minimum.reduce(
        (
            segment_distance(a, b),
            segment_distance(b, c),
            segment_distance(c, a),
        )
    )
    return float(np.min(np.where(inside, plane_distance, edge_distance)))


def _cad_gripper_clearance(closure: float, grip_depth: float) -> float:
    centre = np.array((0.0, grip_depth, 0.0))
    return min(
        _point_triangle_distance(centre, triangles)
        for triangles in _cad_finger_triangles_local(closure)
    )


def _gripper_frame_basis(gripper: FingerGripper, theta_base: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (axis, u0, v0, basis) for the local CAD/gripper frame.

    Basis columns map local l3_roll frame axes to world: local x -> -u0,
    local y -> axis (tool/wrist axis), local z -> v0.
    """
    axis = np.asarray(gripper.axis, dtype=float)
    u0 = np.asarray(_gripper_zero_roll_reference(theta_base, gripper.axis), dtype=float)
    v0 = np.cross(axis, u0)
    roll = math.radians(gripper.gripper_roll)
    u0, v0 = (
        u0 * math.cos(roll) + v0 * math.sin(roll),
        v0 * math.cos(roll) - u0 * math.sin(roll),
    )
    basis = np.column_stack((-u0, axis, v0))
    return axis, u0, v0, basis


def _cad_finger_faces_world(
    gripper: FingerGripper,
    theta_base: float,
    closure: float,
) -> tuple[np.ndarray, ...]:
    _, _, _, basis = _gripper_frame_basis(gripper, theta_base)
    mount = np.asarray(gripper.gripper_mount.coords(), dtype=float)
    return tuple(
        triangles @ basis.T + mount
        for triangles in _cad_finger_triangles_local(closure)
    )



def _finger_curl(config: RobotConfig) -> float:
    """Total inward curl of one rigid finger, in radians."""
    return math.radians(config.finger_curl_deg)


def _finger_arc_radius(config: RobotConfig) -> float:
    """Radius of the circular arc a rigid finger follows."""
    alpha = _finger_curl(config)
    return config.finger_length / alpha if alpha else config.finger_length


def _finger_base_radius(config: RobotConfig) -> float:
    """Radius of the ring the three finger bases sit on.

    Chosen so a fully closed finger's tip lands exactly on the tool axis, which
    is what lets a curled finger close *onto* the axis rather than through it.
    """
    arc = _finger_arc_radius(config)
    return arc * (1.0 - math.cos(_finger_curl(config)))


def _grip_depth(config: RobotConfig) -> float:
    """On-axis depth of the grasp centre, in millimetres.

    A CONSTANT.  The grasp point is the object centre, which does not move when
    the fingers swing.  Deriving it from the finger angle instead (the old
    ``l_g = finger_length * cos(spread)``) leaked the gripper opening into the
    kinematic chain, so one target solved to different joints at different
    openings and the reach envelope became a family of curves.
    """
    return _finger_arc_radius(config) * math.sin(_finger_curl(config))


def _gripper_pose_params(
    config: RobotConfig, opening: float | None = None
) -> Tuple[float, float, float, int]:
    """(spread_rad, cos(spread), grip_depth, finger_count) for a closure value.

    value 0 (fully open) -> swing = finger_opening_deg;
    value 1 (closed)     -> swing 0, fingertips converge ON the tool axis.

    ``spread`` is the swing of the whole rigid finger about its base; it still
    varies with the gripper value.  The returned grip depth deliberately does
    NOT -- see :func:`_grip_depth`.
    """
    closure = config.gripper_opening if opening is None else opening
    if not 0.0 <= closure <= 1.0:
        raise ValueError(f"gripper closure must be in [0, 1]; got {closure!r}.")
    spread = math.radians(config.finger_opening_deg) * (1.0 - closure)
    return spread, math.cos(spread), _grip_depth(config), config.gripper_fingers


def _finger_arc(
    mount: CartesianPoint,
    axis: Tuple[float, float, float],
    radial: Tuple[float, float, float],
    spread_rad: float,
    config: RobotConfig,
    samples: int = FINGER_PATH_SAMPLES,
) -> Tuple[CartesianPoint, ...]:
    """Centreline of ONE rigid curled finger, from base to tip.

    The finger is a circular arc of fixed curvature -- a talon.  It is one rigid
    piece: there is no joint anywhere along it, and the opening only swings the
    whole piece about its base.  With arc radius ``R``, total curl ``alpha`` and
    arc length ``L``, the tangent has swept ``theta(s) = spread - alpha*s/L`` by
    arc length ``s``, so integrating the tangent along the finger gives

        axial(s)  = R * (sin(spread) - sin(spread - alpha*s/L))
        radial(s) = R_base + R * (cos(spread - alpha*s/L) - cos(spread))

    The base sits ``R_base`` out along ``radial``.  Both expressions are
    continuous as ``alpha -> 0``, where they reduce to the straight finger
    ``s*cos(spread)`` / ``s*sin(spread)``; that limit is handled explicitly to
    avoid dividing by zero.
    """
    alpha = _finger_curl(config)
    length = config.finger_length
    arc = _finger_arc_radius(config)
    base_radius = _finger_base_radius(config)
    base = mount.coords()

    points = []
    for i in range(samples + 1):
        s = length * i / samples
        if alpha <= 1e-12:
            axial, rad_off = s * math.cos(spread_rad), s * math.sin(spread_rad)
        else:
            theta = spread_rad - alpha * s / length
            axial = arc * (math.sin(spread_rad) - math.sin(theta))
            rad_off = base_radius + arc * (math.cos(theta) - math.cos(spread_rad))
        points.append(
            CartesianPoint(
                base[0] + axial * axis[0] + rad_off * radial[0],
                base[1] + axial * axis[1] + rad_off * radial[1],
                base[2] + axial * axis[2] + rad_off * radial[2],
            )
        )
    return tuple(points)


def _point_segment_distance(
    point: CartesianPoint,
    start: CartesianPoint,
    end: CartesianPoint,
) -> float:
    """Shortest distance from a point to a finite line segment, in mm."""
    px = point.coords()
    a = start.coords()
    b = end.coords()
    d = tuple(b[i] - a[i] for i in range(3))
    length_sq = sum(value * value for value in d)
    if length_sq <= 0.0:
        return math.dist(px, a)
    t = sum((px[i] - a[i]) * d[i] for i in range(3)) / length_sq
    t = max(0.0, min(1.0, t))
    closest = tuple(a[i] + t * d[i] for i in range(3))
    return math.dist(px, closest)


def finger_clearance(
    closure: float,
    config: RobotConfig = DEFAULT_CONFIG,
) -> float:
    """Analytical centreline distance for a closure value.

    Used by custom, non-CAD configurations. The default local CAD setup uses
    STL surface distance in :func:`closure_for_ball_radius`.
    """
    spread_rad, _, grip_depth, n_fingers = _gripper_pose_params(config, closure)
    mount = CartesianPoint(0.0, 0.0, 0.0)
    centre = CartesianPoint(0.0, 0.0, grip_depth)
    axis = (0.0, 0.0, 1.0)
    best = math.inf
    for k in range(n_fingers):
        azimuth = 2.0 * math.pi * k / n_fingers
        radial = (math.cos(azimuth), math.sin(azimuth), 0.0)
        path = _finger_arc(mount, axis, radial, spread_rad, config)
        for start, end in zip(path, path[1:]):
            best = min(best, _point_segment_distance(centre, start, end))
    return best


def closure_for_ball_radius(
    ball_radius: float,
    finger_radius: float = FINGER_RADIUS_MM,
    config: RobotConfig = DEFAULT_CONFIG,
    contact_overlap_mm: float = FINGER_CONTACT_OVERLAP_MM,
) -> float:
    """Return the servo closure that first contacts a centred sphere."""
    radius = float(ball_radius)
    finger = float(finger_radius)
    overlap = max(0.0, float(contact_overlap_mm))
    if radius <= 0.0:
        raise ValueError("ball_radius must be positive.")
    if finger < 0.0:
        raise ValueError("finger_radius cannot be negative.")
    if config == DEFAULT_CONFIG:
        # CAD path uses STL surface clearance; overlap is a penetration target.
        target = radius - overlap
        if _cad_gripper_clearance(0.0, _grip_depth(config)) <= target:
            return 0.0
        previous = 0.0
        for sample in range(1, 101):
            current = sample / 100.0
            if _cad_gripper_clearance(current, _grip_depth(config)) <= target:
                low, high = previous, current
                for _ in range(30):
                    middle = (low + high) / 2.0
                    if _cad_gripper_clearance(
                        middle, _grip_depth(config)
                    ) > target:
                        low = middle
                    else:
                        high = middle
                return high
            previous = current
        return 1.0

    maximum_radius = finger_clearance(0.0, config) - finger
    if radius > maximum_radius + 1e-9:
        raise ValueError(
            f"Ball radius {radius:g} mm is too large for this gripper; "
            f"maximum is about {maximum_radius:.1f} mm."
        )
    target = radius + max(0.0, finger - FINGER_CONTACT_OVERLAP_MM)
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = (low + high) / 2.0
        if finger_clearance(middle, config) >= target:
            low = middle
        else:
            high = middle
    return low


def min_finger_distance(
    angles: JointAngles,
    opening: float | None,
    ball_centre: CartesianPoint,
    config: RobotConfig = DEFAULT_CONFIG,
) -> float:
    """Shortest distance from a ball centre to the posed finger centrelines."""
    gripper = gripper_pose(
        angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
        config, opening, angles.joint4,
    )
    best = math.inf
    for path in gripper.finger_paths:
        for start, end in zip(path, path[1:]):
            best = min(best, _point_segment_distance(ball_centre, start, end))
    return best


# =====================================================================
# 5. FORWARD KINEMATICS
# =====================================================================


def _fk_parts(
    theta_base: float, joint1: float, joint2: float, joint3: float, config: RobotConfig
) -> Tuple[CartesianPoint, CartesianPoint, CartesianPoint, CartesianPoint, CartesianPoint]:
    """Return base, joint1, joint2, joint3, and gripper_mount (radians in)."""
    _check_finite(theta_base, "theta_base (rad)")
    _check_finite(joint1, "joint1 (rad)")
    _check_finite(joint2, "joint2 (rad)")
    _check_finite(joint3, "joint3 (rad)")

    l1n = config.l1
    l2n = config.l2
    l3n = config.l3
    cb = math.cos(theta_base)
    sb = math.sin(theta_base)

    base = CartesianPoint(0.0, 0.0, 0.0)
    joint1_pos = CartesianPoint(0.0, 0.0, config.l0)

    link2_angle = joint1 + joint2
    joint2_radial = l1n * math.cos(joint1)
    joint2_height = config.l0 + l1n * math.sin(joint1)
    joint2_pos = CartesianPoint(
        joint2_radial * cb, joint2_radial * sb, joint2_height
    )

    link3_angle = link2_angle + joint3
    joint3_radial = joint2_radial + l2n * math.cos(link2_angle)
    joint3_height = joint2_height + l2n * math.sin(link2_angle)
    joint3_pos = CartesianPoint(
        joint3_radial * cb, joint3_radial * sb, joint3_height
    )

    gripper_angle = link3_angle
    gripper_radial = joint3_radial + l3n * math.cos(gripper_angle)
    gripper_height = joint3_height + l3n * math.sin(gripper_angle)
    gripper_mount = CartesianPoint(
        gripper_radial * cb, gripper_radial * sb, gripper_height
    )
    return base, joint1_pos, joint2_pos, joint3_pos, gripper_mount


def _gripper_zero_roll_reference(
    theta_base: float,
    ax: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Zero-roll finger reference, locked to the arm plane.

    The old world-up reference collapsed when the tool pointed straight down
    and fell back to world X, which looked like an uncommanded roll as the base
    yawed.  The arm plane's normal is perpendicular to every reachable tool
    axis, follows the base, and never degenerates.  The radial direction is a
    fallback only for an axis outside this arm's radial-Z plane.
    """
    cb = math.cos(theta_base)
    sb = math.sin(theta_base)
    candidates = (
        (sb, -cb, 0.0),  # radial x world-up: the arm-plane normal
        (cb, sb, 0.0),
        (0.0, 0.0, 1.0),
    )
    for candidate in candidates:
        dot = sum(candidate[i] * ax[i] for i in range(3))
        projected = tuple(candidate[i] - dot * ax[i] for i in range(3))
        norm = math.sqrt(sum(value * value for value in projected))
        if norm > 1e-9:
            return cast(
                Tuple[float, float, float],
                tuple(value / norm for value in projected),
            )
    return (1.0, 0.0, 0.0)  # unreachable for a unit tool axis


def _gripper_pose(
    theta_base: float, joint1: float, joint2: float, joint3_angle: float,
    config: RobotConfig, opening: float | None = None, gripper_roll: float = 0.0,
) -> FingerGripper:
    """Finger-gripper geometry for angles in RADIANS."""
    _check_finite(gripper_roll, "joint4 (deg)")
    _, joint1_pos, joint2_pos, joint3_pos, gripper_mount = _fk_parts(
        theta_base, joint1, joint2, joint3_angle, config
    )

    spread_rad, _, l_g, n_fingers = _gripper_pose_params(config, opening)
    link2_angle = joint1 + joint2
    link3_angle = link2_angle + joint3_angle
    gripper_angle = link3_angle
    cb = math.cos(theta_base)
    sb = math.sin(theta_base)
    ax = (
        math.cos(gripper_angle) * cb,
        math.cos(gripper_angle) * sb,
        math.sin(gripper_angle),
    )

    # Zero roll is arm-aligned, so base yaw no longer looks like wrist roll.
    u0 = _gripper_zero_roll_reference(theta_base, ax)
    v0 = _cross3(ax, u0)
    roll = math.radians(gripper_roll)
    u0, v0 = (
        tuple(u0[i] * math.cos(roll) + v0[i] * math.sin(roll) for i in range(3)),
        tuple(v0[i] * math.cos(roll) - u0[i] * math.sin(roll) for i in range(3)),
    )

    grip_point = CartesianPoint(
        gripper_mount.x + l_g * ax[0],
        gripper_mount.y + l_g * ax[1],
        gripper_mount.z + l_g * ax[2],
    )

    tips = []
    paths = []
    for k in range(n_fingers):
        azimuth = 2.0 * math.pi * k / n_fingers
        radial = (
            math.cos(azimuth) * u0[0] + math.sin(azimuth) * v0[0],
            math.cos(azimuth) * u0[1] + math.sin(azimuth) * v0[1],
            math.cos(azimuth) * u0[2] + math.sin(azimuth) * v0[2],
        )
        path = _finger_arc(gripper_mount, ax, radial, spread_rad, config)
        paths.append(path)
        tips.append(path[-1])

    opening_eff = config.gripper_opening if opening is None else opening
    return FingerGripper(
        joint1=joint1_pos,
        joint2=joint2_pos,
        joint3=joint3_pos,
        gripper_mount=gripper_mount,
        axis=ax,
        spread=math.degrees(spread_rad),
        fingertips=tuple(tips),
        grip_point=grip_point,
        opening=opening_eff,
        finger_paths=tuple(paths),
        gripper_roll=gripper_roll,
    )


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Vector (cross) product of two 3-vectors."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _fk_rad(
    theta_base: float, joint1: float, joint2: float, joint3: float,
    config: RobotConfig, opening: float | None = None, gripper_roll: float = 0.0,
) -> CartesianPoint:
    """Forward kinematics (all angles in RADIANS): returns the GRIP POINT."""
    return _gripper_pose(
        theta_base, joint1, joint2, joint3, config, opening, gripper_roll
    ).grip_point


def forward_kinematics(
    theta_base: float,
    joint1: float,
    joint2: float,
    joint3: float,
    config: RobotConfig = DEFAULT_CONFIG,
    opening: float | None = None,
    gripper_roll: float = 0.0,
) -> CartesianPoint:
    """Forward kinematics: returns the GRIP POINT (fingertip centroid).

    ``theta_base``/``joint1``/``joint2``/``joint3`` in degrees; ``opening`` is
    normalized closure 0..1 (0 = open, 1 = closed) and defaults to
    ``config.gripper_opening``.  See the module docstring for
    the model (commanded wrist angle, effective forearm).
    """
    return _fk_rad(
        _to_rad(theta_base), _to_rad(joint1), _to_rad(joint2), _to_rad(joint3),
        config, opening, gripper_roll,
    )


def gripper_pose(
    theta_base: float,
    joint1: float,
    joint2: float,
    joint3: float,
    config: RobotConfig = DEFAULT_CONFIG,
    opening: float | None = None,
    gripper_roll: float = 0.0,
) -> FingerGripper:
    """Full simulated gripper geometry for a pose (all angles in degrees)."""
    return _gripper_pose(
        _to_rad(theta_base), _to_rad(joint1), _to_rad(joint2), _to_rad(joint3),
        config, opening, gripper_roll,
    )


def _wrap_deg(value: float) -> float:
    """Normalize a degree angle to (-180, 180]."""
    return math.degrees(_wrap_angle(math.radians(float(value))))


def _absolute_world_roll(
    angles: JointAngles,
    reference: Tuple[float, float, float],
    config: RobotConfig,
) -> float:
    """Zero-relative roll that aligns CAD finger 1 with ``reference``."""
    theta = _to_rad(angles.theta_base)
    pose = _gripper_pose(
        theta, _to_rad(angles.joint1), _to_rad(angles.joint2),
        _to_rad(angles.joint3), config, 0.0, 0.0,
    )
    axis = pose.axis
    u0 = _gripper_zero_roll_reference(theta, axis)
    v0 = _cross3(axis, u0)

    wanted = tuple(float(value) for value in reference)
    for candidate in (wanted, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), u0):
        dot = sum(value * axis[i] for i, value in enumerate(candidate))
        projected = tuple(
            value - dot * axis[i] for i, value in enumerate(candidate)
        )
        norm = math.sqrt(sum(value * value for value in projected))
        if norm > 1e-9:
            break
    else:
        return 0.0  # degenerate tool frame; zero roll is the only sane choice

    projected = tuple(value / norm for value in projected)
    angle = math.degrees(math.atan2(
        sum(value * v0[i] for i, value in enumerate(projected)),
        sum(value * u0[i] for i, value in enumerate(projected)),
    ))
    return _wrap_deg(angle - _CAD_FINGER1_AZIMUTH_DEG)


def _finger_zero_direction(
    angles: JointAngles,
    config: RobotConfig = DEFAULT_CONFIG,
) -> Tuple[float, float, float]:
    """World direction of CAD finger 1, including its commanded roll."""
    theta = _to_rad(angles.theta_base)
    pose = _gripper_pose(
        theta, _to_rad(angles.joint1), _to_rad(angles.joint2),
        _to_rad(angles.joint3), config, 0.0, 0.0,
    )
    u0 = _gripper_zero_roll_reference(theta, pose.axis)
    v0 = _cross3(pose.axis, u0)
    roll = math.radians(
        angles.joint4 + _CAD_FINGER1_AZIMUTH_DEG
    )
    return cast(
        Tuple[float, float, float],
        tuple(u0[i] * math.cos(roll) + v0[i] * math.sin(roll)
              for i in range(3)),
    )


def world_aligned_roll(
    angles: JointAngles,
    *,
    home_angles: JointAngles | None = None,
    current_roll: float = 0.0,
    reference: Tuple[float, float, float] = WORLD_ROLL_REFERENCE,
    config: RobotConfig = DEFAULT_CONFIG,
) -> float:
    """Commanded ``gripper_roll`` that keeps a finger world-aligned.

    The fixed world direction is CAD finger 1 at ``home_angles`` when supplied;
    that keeps home at its saved roll. The target pose's tool axis and zero-roll
    finger frame then give ``gripper_fingers`` equivalent commands; the one
    closest to ``current_roll`` is chosen so interpolation takes the shortest
    path and does not spin the wrist unnecessarily.
    """
    world_reference: Tuple[float, float, float] = (
        _finger_zero_direction(home_angles, config)
        if home_angles is not None
        else (float(reference[0]), float(reference[1]), float(reference[2]))
    )
    target = _absolute_world_roll(angles, world_reference, config)
    count = max(1, int(config.gripper_fingers))
    candidates = [
        _wrap_deg(target + 360.0 * index / count)
        for index in range(count)
    ]
    current = _wrap_deg(current_roll)
    return min(
        candidates,
        key=lambda value: abs(_wrap_deg(value - current)),
    )


def finger_tips(
    theta_base: float,
    joint1: float,
    joint2: float,
    joint3: float,
    config: RobotConfig = DEFAULT_CONFIG,
    opening: float | None = None,
    gripper_roll: float = 0.0,
) -> Tuple[CartesianPoint, ...]:
    """The ``gripper_fingers`` fingertip positions (degrees in, mm out)."""
    return _gripper_pose(
        _to_rad(theta_base), _to_rad(joint1), _to_rad(joint2), _to_rad(joint3),
        config, opening, gripper_roll,
    ).fingertips


def tool_reach(config: RobotConfig, opening: float | None = None) -> float:
    """Rigid reach from the wrist joint to the grip point (L3 + grip depth)."""
    _, _, l_g, _ = _gripper_pose_params(config, opening)
    return config.l3 + l_g


def forearm_for_joint3(
    joint3: float, config: RobotConfig, opening: float | None = None
) -> Tuple[float, float]:
    """Effective forearm length and direction for ``joint3`` (radians in).

    ``L2 + (L3 + grip_depth) * e^(i*joint3)`` collapses the arm to a plain
    two-link problem.  Returns ``(m, delta)``; this is the shared version of
    the helper the original single-file Dum-E used during IK searches.
    """
    tool = tool_reach(config, opening)
    real = config.l2 + tool * math.cos(joint3)
    imag = tool * math.sin(joint3)
    return math.hypot(real, imag), math.atan2(imag, real)


def _reach_bounds_with_joint3(config: RobotConfig, joint3: float, opening: float | None = None) -> Tuple[float, float]:
    """Geometric reach bounds for the GRIP POINT with a given joint3 angle.

    Measured from joint1.  ``opening`` is accepted for API stability but no
    longer changes the result: the grip depth is a constant, so there is one
    envelope per joint3 rather than a family of them.
    """
    m, _ = forearm_for_joint3(joint3, config, opening)
    return abs(config.l1 - m), config.l1 + m


def _ik_rad(
    x: float, y: float, z: float, joint2_up: bool, config: RobotConfig,
    joint3: float, opening: float | None = None, gripper_roll: float = 0.0
) -> JointAngles:
    """Inverse kinematics core; angles in RADIANS.  Raises ``ValueError``
    for targets outside the geometric workspace or numerically invalid.
    Cartesian targets are world-frame coordinates, with joint1 at z=L0.
    joint3 is the L3 angle relative to L2 (radians).
    """
    for name, v in (("x", x), ("y", y), ("z", z)):
        _check_finite(v, name)

    l1n = config.l1
    spread, _, l_g, _ = _gripper_pose_params(config, opening)
    phi3 = joint3
    # Effective forearm: L2 + (L3 + l_g) * e^(i*joint3)
    real = config.l2 + (config.l3 + l_g) * math.cos(phi3)
    imag = (config.l3 + l_g) * math.sin(phi3)
    m = math.hypot(real, imag)
    delta = math.atan2(imag, real)
    min_reach = abs(config.l1 - m)
    max_reach = config.l1 + m

    theta_base = math.atan2(y, x)
    r = math.hypot(x, y)

    # Step 2: collapse to the radial-Z 2-link problem from joint1.
    height = z - config.l0
    d2 = r * r + height * height
    d = math.sqrt(d2)

    # Geometric workspace check.
    if d < min_reach - REACH_EPSILON_MM or d > max_reach + REACH_EPSILON_MM:
        raise ValueError(
            f"Target is outside the robot workspace: distance to joint1 pivot "
            f"{d:.3f} mm not within [{min_reach:.3f}, {max_reach:.3f}] mm."
        )

    # Guard against targets sitting essentially on the joint1 axis.
    if d <= MIN_D_SHARE_LIMIT:
        raise ValueError(
            "Target is too close to the joint1 reference point "
            "(degenerate law-of-cosines limit); target is unreachable."
        )

    # Step 3: effective elbow angle te' = joint2 + delta by the law of
    # cosines, using the FK identity
    #   d^2 = L1^2 + m^2 + 2*L1*m*cos(te'),   te' = joint2 + delta
    # so  cos(te') = (d^2 - L1^2 - m^2) / (2*L1*m).
    cos_tep = (d2 - l1n * l1n - m * m) / (2.0 * l1n * m)
    cos_tep = _clamp(cos_tep, -1.0, 1.0)
    te_abs = math.acos(cos_tep)  # in [0, pi]

    # Step 4: joint-1 angle.  Two triangle angles:
    #   psi   = bearing of the target in the radial-Z plane
    #   gamma = interior angle at joint 1 between the line to the
    #           target and the direction of link 1.
    psi = math.atan2(height, r)
    cos_gamma = (l1n * l1n + d2 - m * m) / (2.0 * l1n * d)
    cos_gamma = _clamp(cos_gamma, -1.0, 1.0)
    gamma = math.acos(cos_gamma)

    # The two sign pairings are forced:
    #   joint2-up   => joint1 = psi + gamma, te' = -te_abs
    #   joint2-down => joint1 = psi - gamma, te' = +te_abs
    # then recover the PHYSICAL elbow angle:  joint2 = te' - delta.
    if joint2_up:
        joint1 = psi + gamma
        joint2 = -te_abs - delta
    else:
        joint1 = psi - gamma
        joint2 = +te_abs - delta

    joint_angles = JointAngles(
        theta_base=_wrap_angle(theta_base),
        joint1=_wrap_angle(joint1),
        joint2=_wrap_angle(joint2),
        joint3=joint3,  # pass through the given joint3
        joint4=gripper_roll,
    )
    # Final propagation guard: never emit NaN/Inf silently.
    for angle in (joint_angles.theta_base, joint_angles.joint1, joint_angles.joint2):
        if not math.isfinite(angle):
            raise ValueError("IK produced a non-finite angle; target is invalid.")
    return joint_angles


def _ik_stem_world(
    x: float,
    y: float,
    z: float,
    joint2_up: bool,
    config: RobotConfig,
    opening: float | None = None,
    stem_deg: float = STEM_DOWN_ANGLE_DEG,
    gripper_roll: float = 0.0,
) -> JointAngles:
    """Inverse kinematics for a FIXED ABSOLUTE stem orientation.

    Used by the ``joint3="down"`` mode.  Unlike the general solver, which is
    handed a wrist angle and folds L3 + grip depth into an effective forearm,
    this one constrains where the stem points in the world: the returned pose
    always satisfies

        joint1 + joint2 + joint3 == stem_deg

    so the gripper approaches the target along a vertical line no matter how
    the arm is folded.

    Because the stem is rigid, fixing its absolute direction makes its
    contribution to the grip point a known constant vector.  Subtracting that
    vector from the target leaves a plain 2-link ``(L1, L2)`` problem, which is
    why this is closed-form like the general solver rather than iterative.

    Returns degrees.  Raises ``ValueError`` when the target is unreachable for
    this wrist orientation.  Joint limits are intentionally NOT applied.
    """
    for name, v in (("x", x), ("y", y), ("z", z)):
        _check_finite(v, name)

    stem = math.radians(stem_deg)
    spread, _, l_g, _ = _gripper_pose_params(config, opening)
    tool = config.l3 + l_g  # rigid stem + grip depth, length of the known vector

    # Peel the known stem vector off the target: the remaining point is what
    # links 1 and 2 alone would have to reach.
    theta_base = math.atan2(y, x)
    r = math.hypot(x, y)
    r -= tool * math.cos(stem)
    height = (z - config.l0) - tool * math.sin(stem)

    d2 = r * r + height * height
    d = math.sqrt(d2)
    min_reach = abs(config.l1 - config.l2)
    max_reach = config.l1 + config.l2

    if d <= MIN_D_SHARE_LIMIT:
        raise ValueError(
            "Target is too close to the joint1 reference point for a "
            "straight-down wrist; target is unreachable."
        )

    if d < min_reach - REACH_EPSILON_MM or d > max_reach + REACH_EPSILON_MM:
        raise ValueError(
            f"Target is unreachable with a straight-down wrist: after removing the "
            f"stem offset the links must span {d:.3f} mm, outside "
            f"[{min_reach:.3f}, {max_reach:.3f}] mm. Use another joint3 value "
            f"(or \"auto\") for this target."
        )

    # Standard 2-link solve on the peeled-off point, same branch pairing and
    # clamping conventions as _ik_rad.
    psi = math.atan2(height, r)
    cos_gamma = (config.l1 * config.l1 + d2 - config.l2 * config.l2) / (2.0 * config.l1 * d)
    gamma = math.acos(_clamp(cos_gamma, -1.0, 1.0))
    cos_te = (d2 - config.l1 * config.l1 - config.l2 * config.l2) / (2.0 * config.l1 * config.l2)
    te = math.acos(_clamp(cos_te, -1.0, 1.0))

    if joint2_up:
        joint1 = psi + gamma
        joint2 = -te
    else:
        joint1 = psi - gamma
        joint2 = +te

    # joint3 is a consequence of the constraint, not an input.
    joint3 = stem - joint1 - joint2

    joint_angles = JointAngles(
        theta_base=_to_deg(_wrap_angle(theta_base)),
        joint1=_to_deg(_wrap_angle(joint1)),
        joint2=_to_deg(_wrap_angle(joint2)),
        joint3=_to_deg(_wrap_angle(joint3)),
        joint4=gripper_roll,
    )
    for angle in (
        joint_angles.theta_base,
        joint_angles.joint1,
        joint_angles.joint2,
        joint_angles.joint3,
    ):
        if not math.isfinite(angle):
            raise ValueError("IK produced a non-finite angle; target is invalid.")
    return joint_angles


def inverse_kinematics(
    x: float,
    y: float,
    z: float,
    joint2_up: bool = True,
    config: RobotConfig = DEFAULT_CONFIG,
    opening: float | None = None,
    joint3: float | str = -60.0,
    gripper_roll: float = 0.0,
) -> JointAngles:
    """Inverse kinematics for the GRIP POINT (degrees in, `JointAngles` out).

    ``theta_base = atan2(y, x)``; the radial-Z 2-link problem is solved by
    the law of cosines with effective forearm computed from L2, L3, l_g, and joint3.
    ``joint2_up`` chooses the sign of ``te' = joint2 + delta`` (up: negative, down: positive);
    physical ``joint2 = te' - delta``.  Raises ``ValueError`` for targets outside
    the geometric workspace, degenerate targets near the joint1 pivot, or
    non-finite input.  Joint limits are intentionally NOT applied here - use
    ``check_joint_limits`` separately.

    ``joint3`` is the L3 wrist angle in degrees RELATIVE to L2, or one of two
    strings:

    ``"auto"``
        search for a joint3 that reaches the target within the joint limits,
    preferring the elbow branch selected by ``joint2_up`` and then trying
    the alternate branch if necessary.
    ``"down"``
        instead solve for joint3 so the stem points straight DOWN in the world
        frame, i.e. ``joint1 + joint2 + joint3 == -90``.  This constrains the
        absolute tool orientation rather than the wrist angle relative to the
        forearm, so the gripper approaches along a vertical line regardless of
        posture.  The reachable span is narrower than a free wrist: the links
        must span ``|L1 - L2| <= d <= L1 + L2`` after the stem offset is
        removed from the target.
    """
    _check_finite(gripper_roll, "joint4 (deg)")
    if isinstance(joint3, str):
        mode = joint3.strip().lower()
        if mode == "auto":
            return _inverse_kinematics_auto_joint3(
                x, y, z, joint2_up, config, opening, gripper_roll
            )
        if mode == "down":
            return _ik_stem_world(
                x, y, z, joint2_up, config, opening, gripper_roll=gripper_roll
            )
        raise ValueError(
            f"Unknown joint3 mode {joint3!r}; expected a number in degrees, "
            f'"auto", or "down".'
        )
    angles_rad = _ik_rad(
        x, y, z, joint2_up, config, math.radians(joint3), opening, gripper_roll
    )
    return JointAngles(
        theta_base=_to_deg(angles_rad.theta_base),
        joint1=_to_deg(angles_rad.joint1),
        joint2=_to_deg(angles_rad.joint2),
        joint3=joint3,
        joint4=angles_rad.joint4,
    )


# =====================================================================
# 7. WORKSPACE VALIDATION
# =====================================================================


def _inverse_kinematics_auto_joint3(
    x: float,
    y: float,
    z: float,
    joint2_up: bool,
    config: RobotConfig,
    opening: float | None,
    gripper_roll: float,
) -> JointAngles:
    """Search for a joint3 value on the requested elbow branch that makes the
    target reachable with all joints within limits.

    Strategy:
    1. Try default joint3 (-60°) first
    2. Search through joint3 range in steps, preferring values closer to -60° (default)
    3. Return the first valid solution on the requested ``joint2_up`` branch
    """
    # Define search range for joint3
    j3_min, j3_max = config.joint_limits.get("joint3", (-120.0, 120.0))

    # Order of joint3 values to try: prefer default (-60), then sweep outward
    candidates = [-60.0]
    step = 5.0
    max_offset = max(abs(j3_min + 60), abs(j3_max + 60))
    for offset in range(int(step), int(max_offset) + 1, int(step)):
        candidates.append(-60.0 + offset)
        candidates.append(-60.0 - offset)

    # Clamp candidates to limits and remove duplicates
    seen = set()
    unique_candidates = []
    for c in candidates:
        if j3_min <= c <= j3_max and c not in seen:
            seen.add(c)
            unique_candidates.append(c)

    for branch in (joint2_up, not joint2_up):
        for j3 in unique_candidates:
            # Check geometric reachability first (fast check).
            if not is_reachable(x, y, z, config, math.radians(j3), opening):
                continue
            try:
                angles_rad = _ik_rad(
                    x, y, z, branch, config, math.radians(j3), opening,
                    gripper_roll,
                )
            except ValueError:
                continue
            candidate = JointAngles(
                theta_base=_to_deg(angles_rad.theta_base),
                joint1=_to_deg(angles_rad.joint1),
                joint2=_to_deg(angles_rad.joint2),
                joint3=j3,
                joint4=angles_rad.joint4,
            )
            if check_joint_limits(
                candidate.theta_base, candidate.joint1, candidate.joint2,
                candidate.joint3, config, candidate.gripper_roll
            ):
                return candidate

    # If we got here, no valid joint3 found
    raise ValueError(f"No valid joint3 found in range [{j3_min:.1f}, {j3_max:.1f}] for target ({x:.1f}, {y:.1f}, {z:.1f})")


def is_reachable(
    x: float, y: float, z: float, config: RobotConfig = DEFAULT_CONFIG,
    joint3: float = math.radians(-60.0), opening: float | None = None
) -> bool:
    """Geometric reachability of the grip-point target, independent of joint
    limits: reachable iff ``|L1 - m| - eps <= d <= L1 + m + eps`` with
    ``d = hypot(hypot(x, y), z - L0)`` measured from the joint1 pivot.
    joint3 is the L3 angle relative to L2 (radians).
    """
    for name, v in (("x", x), ("y", y), ("z", z)):
        if not math.isfinite(v):
            return False
    r = math.hypot(x, y)
    d = math.hypot(r, z - config.l0)
    min_reach, max_reach = _reach_bounds_with_joint3(config, joint3, opening)
    return (min_reach - REACH_EPSILON_MM) <= d <= (max_reach + REACH_EPSILON_MM)


# =====================================================================
# 8. JOINT-LIMIT VALIDATION
# =====================================================================


def check_joint_limits(
    theta_base: float,
    joint1: float,
    joint2: float,
    joint3: float,
    config: RobotConfig = DEFAULT_CONFIG,
    gripper_roll: float = 0.0,
) -> bool:
    """Check all five commanded joint limits (angles in DEGREES): True iff every joint is
    within its configured range (inclusive).  Independent of the IK math -
    validates whether the PHYSICAL arm could achieve a geometric solution.
    """
    if isinstance(config, (int, float)):
        gripper_roll = float(config)
        config = DEFAULT_CONFIG
    angles = {
        "base": theta_base,
        "joint1": joint1,
        "joint2": joint2,
        "joint3": joint3,
        "gripper_roll": gripper_roll,
    }
    for joint, value in angles.items():
        if not math.isfinite(value):
            return False
        lo, hi = config.joint_limits[joint]
        if value < lo or value > hi:
            return False
    return True


def requires_joint_limits(
    theta_base: float,
    joint1: float,
    joint2: float,
    joint3: float,
    config: RobotConfig = DEFAULT_CONFIG,
    gripper_roll: float = 0.0,
) -> JointAngles:
    """Like check_joint_limits but raises ValueError when out of range."""
    if isinstance(config, (int, float)):
        gripper_roll = float(config)
        config = DEFAULT_CONFIG
    if not check_joint_limits(
        theta_base, joint1, joint2, joint3, config, gripper_roll
    ):
        detail = {j: f"[{lo}, {hi}]" for j, (lo, hi) in config.joint_limits.items()}
        raise ValueError(
            f"Joint angles out of configured limits "
            f"({theta_base},{joint1},{joint2},{joint3},{gripper_roll}) deg "
            f"(joint4 = {gripper_roll}); limits = {detail}."
        )
    return JointAngles(theta_base, joint1, joint2, joint3, gripper_roll)


def solve_ik_limited(
    x: float,
    y: float,
    z: float,
    *,
    config: RobotConfig = DEFAULT_CONFIG,
    joint2_up: bool = True,
    joint3: float | str = "down",
    opening: float | None = 0.0,
    gripper_roll: float = 0.0,
) -> JointAngles:
    """IK that retries the opposite elbow and rejects out-of-limit poses.

    The animation and its tests both need the same "try the requested elbow,
    then the other one, then reject an unreachable/invalid target" behaviour.
    Keeping it here avoids two drifting copies in GUI code.
    """
    last_error = ""
    for branch in (joint2_up, not joint2_up):
        try:
            angles = inverse_kinematics(
                x, y, z,
                joint2_up=branch, config=config, opening=opening,
                joint3=joint3, gripper_roll=gripper_roll,
            )
        except ValueError as exc:
            last_error = str(exc)
            continue
        if check_joint_limits(
            angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
            config, angles.joint4,
        ):
            return angles
        last_error = "a joint left its configured range"
    raise ValueError(
        f"No limit-valid pose reaches ({x:.1f}, {y:.1f}, {z:.1f}) mm. "
        + (f"Last reason: {last_error}" if last_error else "")
    )


# =====================================================================
# 9. FK -> IK -> FK VERIFICATION
# =====================================================================


def verify_fk_ik(
    n_samples: int = 20,
    config: RobotConfig = DEFAULT_CONFIG,
    opening: float | None = None,
) -> Tuple[float, int, int]:
    """Round-trip harness: random angles -> FK -> XYZ -> IK -> FK (BOTH
    elbow configs).  Exact ANGLE recovery is asserted only for front-facing
    poses (signed radial projection r >= 0); backward-folded poses (r < 0)
    legitimately swap the gripper azimuth by 180 deg, so only the POSITION
    round trip is checked there.

    Returns (max_position_error_mm, samples_passed, samples_total) and
    prints a PASS/FAIL summary (acceptance bar POSITION_TOLERANCE_MM).
    """
    import random

    rng = random.Random(42)
    max_pos_err = 0.0
    max_angle_err_rad = 0.0
    passed = 0
    total = 0

    for _ in range(n_samples):
        base = rng.uniform(*config.joint_limits["base"])
        joint1 = rng.uniform(*config.joint_limits["joint1"])
        joint2 = rng.uniform(*config.joint_limits["joint2"])
        joint3 = rng.uniform(*config.joint_limits.get("joint3", (-120.0, 120.0)))

        target = forward_kinematics(base, joint1, joint2, joint3, config, opening)

        for flag, label in ((True, "joint2-up"), (False, "joint2-down")):
            total += 1
            try:
                recovered = inverse_kinematics(
                    target.x, target.y, target.z, joint2_up=flag, config=config, opening=opening, joint3=joint3
                )
            except ValueError as exc:
                print(f"  FAIL [{label}] angles ({base:.1f},{joint1:.1f},{joint2:.1f},{joint3:.1f}): {exc}")
                continue

            # FK(IK(x,y,z)) must reproduce the original Cartesian target.
            rebuilt = forward_kinematics(
                recovered.theta_base, recovered.joint1, recovered.joint2, recovered.joint3, config, opening
            )
            pos_err = math.hypot(
                rebuilt.x - target.x, math.hypot(rebuilt.y - target.y, rebuilt.z - target.z)
            )
            max_pos_err = max(max_pos_err, pos_err)

            # Assert exact ANGLE round-trip only when the IK flag matches
            # the ORIGINAL geometric elbow configuration (sign of
            # te' = joint2 + delta, NOT the physical joint2 sign) AND the
            # pose is front-facing (r >= 0); backward-folded poses swap
            # azimuth, so only the position check above applies to those.
            spread, _, l_g, _ = _gripper_pose_params(config, opening)
            phi3 = math.radians(joint3)
            real = config.l2 + (config.l3 + l_g) * math.cos(phi3)
            imag = (config.l3 + l_g) * math.sin(phi3)
            delta_rad = math.atan2(imag, real)
            orig_is_joint2_up = (_to_rad(joint2) + delta_rad) <= 0.0
            if flag == orig_is_joint2_up:
                _, _, l_g, _ = _gripper_pose_params(config, opening)
                stem_abs = _to_rad(joint1) + _to_rad(joint2) + math.radians(joint3)
                r_signed = (
                    config.l1 * math.cos(_to_rad(joint1))
                    + config.l2 * math.cos(_to_rad(joint1) + _to_rad(joint2))
                    + (config.l3 + l_g) * math.cos(stem_abs)
                )
                if r_signed >= 0.0:
                    a_err = max(
                        abs(_to_rad(recovered.theta_base) - _to_rad(base)),
                        abs(_to_rad(recovered.joint1) - _to_rad(joint1)),
                        abs(_to_rad(recovered.joint2) - _to_rad(joint2)),
                        abs(_to_rad(recovered.joint3) - _to_rad(joint3)),
                    )
                    max_angle_err_rad = max(max_angle_err_rad, a_err)

            if pos_err <= POSITION_TOLERANCE_MM:
                passed += 1
            else:
                print(
                    f"  FAIL [{label}] pos error {pos_err:9.6f} mm "
                    f"for angles ({base:.2f},{joint1:.2f},{joint2:.2f}) deg"
                )

    ok = passed == total and max_pos_err <= POSITION_TOLERANCE_MM
    status = "PASS" if ok else "FAIL"
    print("=" * 56)
    print(f"FK -> IK -> FK verification: {status}")
    print(f"Position error: {max_pos_err:.6f} mm  (tolerance {POSITION_TOLERANCE_MM} mm)")
    print(f"Max angle round-trip error: {math.degrees(max_angle_err_rad):.6f} deg")
    print(f"Samples: {passed}/{total} passed")
    print("=" * 56)
    return max_pos_err, passed, total


# =====================================================================
# 10. 3D VISUALIZATION (matplotlib)
# =====================================================================

BASE_RADIUS_MM: float = 50.0

# Radius of the ball used by the pick-and-place demo.  Kept here so the visual
# sphere and the kinematic grasp centre share one physical value.
BALL_RADIUS_MM: float = 30.0

# Unit-sphere mesh for the ball marker.  The vertices are translated and scaled
# per frame, so the ball is a real world-sized object rather than a pixel dot.
def _unit_sphere_verts(longitudes: int = 20, latitudes: int = 10) -> Tuple:
    u = np.linspace(0.0, 2.0 * math.pi, longitudes + 1)
    v = np.linspace(0.0, math.pi, latitudes + 1)
    xs = np.sin(v)[:, None] * np.cos(u)[None, :]
    ys = np.sin(v)[:, None] * np.sin(u)[None, :]
    zs = np.cos(v)[:, None] * np.ones_like(u)[None, :]
    verts = []
    for i in range(latitudes):
        for j in range(longitudes):
            verts.append((
                (float(xs[i, j]), float(ys[i, j]), float(zs[i, j])),
                (float(xs[i + 1, j]), float(ys[i + 1, j]), float(zs[i + 1, j])),
                (float(xs[i + 1, j + 1]), float(ys[i + 1, j + 1]),
                 float(zs[i + 1, j + 1])),
                (float(xs[i, j + 1]), float(ys[i, j + 1]), float(zs[i, j + 1])),
            ))
    return tuple(verts)


def _tube_segment_verts(
    start: CartesianPoint,
    end: CartesianPoint,
    radius: float,
    sides: int = FINGER_TUBE_SIDES,
    caps: bool = True,
) -> Tuple:
    """Polygons for one capped cylindrical segment.

    Side quads make the tube; end caps stop a joint or fingertip from looking
    hollow.  Caps are separate polygons because a cylinder ring is not a quad.
    """
    if sides < 3:
        raise ValueError(f"tube sides must be >= 3, got {sides}.")
    a = np.asarray(start.coords(), dtype=float)
    b = np.asarray(end.coords(), dtype=float)
    direction = b - a
    length = np.linalg.norm(direction)
    if length <= 1e-9:
        return ()
    axis = direction / length
    reference = np.array((0.0, 0.0, 1.0)) if abs(axis[2]) < 0.9 else np.array((1.0, 0.0, 0.0))
    u = np.cross(axis, reference)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ring_a = a[:, None] + radius * (
        u[:, None] * np.cos(angles)[None, :] + v[:, None] * np.sin(angles)[None, :]
    )
    ring_b = b[:, None] + radius * (
        u[:, None] * np.cos(angles)[None, :] + v[:, None] * np.sin(angles)[None, :]
    )

    def xyz(array: np.ndarray, index: int) -> Tuple[float, float, float]:
        return (float(array[0, index]), float(array[1, index]),
                float(array[2, index]))

    quads = []
    for j in range(sides):
        nxt = (j + 1) % sides
        quads.append((xyz(ring_a, j), xyz(ring_a, nxt),
                      xyz(ring_b, nxt), xyz(ring_b, j)))
    if caps:
        # u x v == axis, so reversing the start ring faces outward at -axis.
        quads.append(tuple(xyz(ring_a, j) for j in reversed(range(sides))))
        quads.append(tuple(xyz(ring_b, j) for j in range(sides)))
    return tuple(quads)


def _set_equal_aspect(ax, points) -> None:
    """Force equal visual scale on all three axes, with symmetric limits."""
    import numpy as np

    xs = np.array([p.x for p in points])
    ys = np.array([p.y for p in points])
    zs = np.array([p.z for p in points])
    span = max(
        float(xs.max() - xs.min()),
        float(ys.max() - ys.min()),
        float(zs.max() - zs.min()),
        1.0,
    )
    mid_x, mid_y, mid_z = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2, (zs.max() + zs.min()) / 2
    ax.set_xlim(mid_x - span, mid_x + span)
    ax.set_ylim(mid_y - span, mid_y + span)
    ax.set_zlim(mid_z - span, mid_z + span)


def _apply_limits(ax, limits) -> None:
    """Set axis limits and keep one millimetre equal on every axis."""
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_zlim(*limits[2])
    set_box_aspect = getattr(ax, "set_box_aspect", None)
    if callable(set_box_aspect):
        set_box_aspect(box_aspect_for_limits(limits))


def _plot_points_for_pose(
    angles: JointAngles,
    config: RobotConfig,
    opening: float | None,
    target: CartesianPoint | None,
) -> list:
    """The key plotted points of one pose (links, wrist, grip, fingertips, target)."""
    a_rad = JointAngles(
        _to_rad(angles.theta_base), _to_rad(angles.joint1), _to_rad(angles.joint2),
        _to_rad(angles.joint3), angles.gripper_roll,
    )
    base, joint1_pos, joint2_pos, joint3, gripper_mount = _fk_parts(
        a_rad.theta_base, a_rad.joint1, a_rad.joint2, a_rad.joint3, config
    )
    gripper = _gripper_pose(
        a_rad.theta_base, a_rad.joint1, a_rad.joint2, a_rad.joint3,
        config, opening, angles.gripper_roll,
    )
    points = [base, joint1_pos, joint2_pos, joint3, gripper_mount, gripper.grip_point]
    points += list(gripper.fingertips)
    for path in gripper.finger_paths:
        points.extend(path)
    points.extend(
        CartesianPoint(BASE_RADIUS_MM * math.cos(angle), BASE_RADIUS_MM * math.sin(angle), 0.0)
        for angle in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)
    )
    if target is not None:
        points.append(target)
    return points


def animation_limits(
    poses: Sequence[JointAngles],
    config: RobotConfig = DEFAULT_CONFIG,
    opening: float | Sequence[float] | None = None,
    target: CartesianPoint | None = None,
):
    """Equal-aspect axis limits that enclose EVERY pose in a trajectory.

    Used by the animation so the axes stay rock-steady for the whole motion
    instead of re-scaling on every frame (which would zoom/pan the view).
    ``opening`` may be a single value (applied to every pose) or one entry
    per pose, so a trajectory whose fingers open/close is still enclosed.
    Falls back to a small unit box for an empty trajectory.
    """
    import numpy as np

    poses = list(poses)
    if opening is None or isinstance(opening, (int, float)):
        openings = [opening] * len(poses)
    else:
        openings = list(opening)
        if len(openings) != len(poses):
            raise ValueError(
                f"opening sequence length {len(openings)} does not match "
                f"pose count {len(poses)}."
            )

    xs, ys, zs = [], [], []
    for angles, op in zip(poses, openings):
        points = _plot_points_for_pose(angles, config, op, target)
        xs.extend(p.x for p in points)
        ys.extend(p.y for p in points)
        zs.extend(p.z for p in points)
    if not xs:
        return ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0))
    # Include the base in the bounds, then use one padded span for all three
    # axes. The view stays compact without hiding the grid origin at (0, 0, 0).
    bounds = [
        (min(0.0, min(values)), max(0.0, max(values)))
        for values in (xs, ys, zs)
    ]
    span = max(max(hi - lo for lo, hi in bounds) * 1.08, 1.0)
    return tuple(
        ((lo + hi - span) / 2.0, (lo + hi + span) / 2.0)
        for lo, hi in bounds
    )


def _set_text_position_3d(artist, xyz: Tuple[float, float, float]) -> None:
    """Position a 3D text artist across Matplotlib versions.

    Matplotlib 3.10+ exposes ``set_position_3d``; older ``Text3D`` artists take
    the full ``(x, y, z)`` tuple through ``set_position`` instead.
    """
    setter = getattr(artist, "set_position_3d", None)
    if callable(setter):
        setter(tuple(float(value) for value in xyz))
    else:
        artist.set_position(tuple(float(value) for value in xyz))


class RobotView:
    """Persistent artists for one Matplotlib 3D axes.

    Rebuilding a 3D axes every frame costs hundreds of
    milliseconds on TkAgg. Building the static geometry once and only replacing
    changing line data keeps each frame cheap. The grid is a single reusable
    artist drawn on the X=0, Y=0 and Z=0 planes, so it meets at the robot base
    without paying for Matplotlib's expensive default 3D panes.
    """

    _GRID_LINES = 5
    # Labels stay centred on the origin, from -1500 to 1500 in 300 mm steps.
    _TICK_LABELS = 11

    def __init__(
        self,
        ax,
        config: RobotConfig = DEFAULT_CONFIG,
        grid_span: float | None = None,
        zones: Sequence | None = None,
        ball_radius: float = BALL_RADIUS_MM,
    ) -> None:
        self.ax = ax
        self.cfg = config
        self.grid_span = grid_span
        self.ball_radius = float(ball_radius)
        self._unit_ball_verts = _unit_sphere_verts()
        self._ball_verts = ()
        self._grid_span = None
        self._limits = None
        # Optional pick/drop zones are drawn in _build so they survive clear().
        self._pick_place_zones: tuple = tuple(zones or ())
        self._build()

    def _build(self) -> None:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        ax = self.ax
        ax.clear()

        def line(**kwargs):
            artists = ax.plot([], [], [], **kwargs)
            try:
                return artists[0]
            except (TypeError, IndexError, KeyError):
                # unittest.Mock (and other stand-ins) is not subscriptable.
                return artists

        m, _ = _grip_parameters(self.cfg, self.cfg.gripper_opening)
        axis_len = (self.cfg.l1 + m) * 0.5

        # The X/Y/Z lines and labels are scale guides, not physical geometry.
        # They are reusable artists refreshed from the current axis limits.
        self._axis_guides = tuple(
            line(color=colour, linewidth=1.2) for colour in ("r", "g", "b")
        )
        self._axis_labels = tuple(
            ax.text(0.0, 0.0, 0.0, label, color=colour, fontsize=10)
            for label, colour in (("X", "r"), ("Y", "g"), ("Z", "b"))
        )

        # Origin marker and the visual-only post below it.  L0 itself is part
        # of the solid link mesh built during draw().
        ax.plot([0], [0], [0], linestyle="None", marker="o",
                color="k", markersize=8)
        ax.text(0, 0, 0, "O", color="k", fontsize=8)
        ax.plot([0, 0], [0, 0], [0, -axis_len * 0.2], color="k", linewidth=3)

        radius, theta = np.meshgrid(
            np.linspace(0.0, BASE_RADIUS_MM, 12),
            np.linspace(0.0, 2.0 * math.pi, 64),
        )
        ax.plot_surface(
            radius * np.cos(theta),
            radius * np.sin(theta),
            np.zeros_like(radius),
            color="dimgray",
            alpha=1.0,
            linewidth=0,
            shade=False,
            label=f"base platform (R={BASE_RADIUS_MM:g} mm)",
        )

        # Optional pick/drop zones.  These are built here (not per frame) so a
        # redraw only has to move the ball marker.  Zone objects are duck-typed:
        # name, kind, center_x/y, half_x/y, surface_z, color, rim_height.
        self._zone_labels = []
        for zone in getattr(self, "_pick_place_zones", ()):
            cx = float(getattr(zone, "center_x", 0.0))
            cy = float(getattr(zone, "center_y", 0.0))
            hx = float(getattr(zone, "half_x", 0.0))
            hy = float(getattr(zone, "half_y", 0.0))
            surface = float(getattr(zone, "surface_z", 0.0))
            colour = str(getattr(zone, "color", "tab:blue"))
            rim = max(0.0, float(getattr(zone, "rim_height", 0.0)))
            gx, gy = np.meshgrid([cx - hx, cx + hx], [cy - hy, cy + hy])
            ax.plot_surface(
                gx, gy, np.full_like(gx, surface),
                color=colour, alpha=1.0, linewidth=0, shade=False,
                label=str(getattr(zone, "name", "zone")),
            )
            corners = (
                (cx - hx, cy - hy), (cx + hx, cy - hy),
                (cx + hx, cy + hy), (cx - hx, cy + hy),
            )
            outline = [(CartesianPoint(x, y, surface + rim))
                       for x, y in corners]
            outline.append(outline[0])
            if rim > 0.0:
                for x, y in corners:
                    outline.extend((
                        CartesianPoint(x, y, surface),
                        CartesianPoint(x, y, surface + rim),
                        CartesianPoint(x, y, surface),
                    ))
            ox, oy, oz = self._joined_arrays([outline])
            ax.plot(ox, oy, oz, color=colour, linewidth=1.8)
            label = ax.text(
                cx, cy, surface + rim + 10.0,
                str(getattr(zone, "name", "zone")), color=colour, fontsize=8,
            )
            self._zone_labels.append(label)

        # Arm links are solid capped tubes, not see-through 2D polylines.
        # Vertices are refreshed from FK every frame, like the finger tubes.
        self._link_tubes = Poly3DCollection(
            _SOLID_PLACEHOLDER_VERTS, facecolors="dimgray", edgecolors="none",
            linewidths=0, shade=True, alpha=1.0, zsort="average",
        )
        self._link_tubes.set_visible(False)
        self._link_tube_verts = ()
        ax.add_collection3d(self._link_tubes)

        # Lightweight wrist-to-gripper connector (visual only; cheap procedural sleeve).
        self._wrist_sleeve = Poly3DCollection(
            _SOLID_PLACEHOLDER_VERTS, facecolors="#8f8f8f", edgecolors="none",
            linewidths=0, shade=True, alpha=1.0, zsort="average",
        )
        self._wrist_sleeve.set_visible(False)
        self._wrist_sleeve_verts = ()
        ax.add_collection3d(self._wrist_sleeve)

        # A real, world-sized sphere: a flat point marker did not scale with
        # the arm and made the ball look like a dot rather than an object.
        self._ball = Poly3DCollection(
            self._unit_ball_verts, facecolors="gold",
            linewidths=0, shade=True, alpha=1.0, zsort="average",
        )
        self._ball.set_visible(False)
        ax.add_collection3d(self._ball)

        # Draw the local CAD STL fingers rather than the old circular-arc claw.
        self._finger_tubes = Poly3DCollection(
            _SOLID_PLACEHOLDER_VERTS, facecolors="#b3b3b3", edgecolors="none",
            linewidths=0, shade=True, alpha=1.0, zsort="average",
        )
        self._finger_tubes.set_visible(False)
        self._finger_tube_verts = ()
        ax.add_collection3d(self._finger_tubes)


        # Numeric labels along the grid edges make the physical scale readable.
        self._tick_labels = {
            axis: [
                ax.text(0.0, 0.0, 0.0, "", color=colour, fontsize=6)
                for _ in range(self._TICK_LABELS)
            ]
            for axis, colour in (("x", "r"), ("y", "g"), ("z", "b"))
        }

        # 3D joint hubs (rendered as small shaded markers). Replaces flat dots.
        self._joint_hubs = []
        joint_specs = [
            ("#d97706", 15.0),  # J1 shoulder
            ("#d97706", 14.0),  # J2 elbow
            ("#d97706", 13.0),  # J3 wrist pitch
            ("#3b82f6", 12.0),  # wrist roll collar
        ]
        for colour, radius in joint_specs:
            hub = Poly3DCollection(
                _SOLID_PLACEHOLDER_VERTS, facecolors=colour, edgecolors="none",
                linewidths=0, shade=True, alpha=1.0, zsort="average",
            )
            hub.set_alpha(1.0)
            hub.set_visible(False)
            ax.add_collection3d(hub)
            self._joint_hubs.append((hub, float(radius)))

        self._grid = line(color="gray", linewidth=0.6, alpha=0.35)
        # Line3D artists are not depth-sorted against the solid
        # Poly3DCollections, so at some camera angles a default-zorder grid
        # paints its lines across the arm and makes it look see-through.
        # Keep the guide grid behind every solid part instead.
        self._grid.set_zorder(-1)
        # Centreline overlays are hidden now that the solids occupy the same
        # space.  Keep the artists so existing callers and tests still work.
        self._chain = line(color="k", linewidth=4)
        self._chain.set_visible(False)
        self._joints = line(linestyle="None", marker="o", markersize=7,
                            color="tab:orange")
        self._finger_paths = line(color="tab:cyan", linewidth=1.6)
        self._finger_paths.set_visible(False)
        self._finger_tips = line(linestyle="None", marker="o", markersize=4,
                                 color="tab:cyan")
        self._finger_tips.set_visible(False)
        self._palm = line(color="dimgray", linewidth=2)
        self._palm.set_visible(False)
        self._grip = line(linestyle="None", marker="o", markersize=1,
                          color="tab:red")
        self._target = line(color="tab:red", linestyle=":", linewidth=1)
        self._target.set_visible(False)
        # Keep the joint readout just INSIDE the axes: ax.set_title() draws
        # above the axes and gets clipped by the tight figure margin.
        self._title = ax.text2D(
            0.5, 0.98, "", transform=ax.transAxes,
            ha="center", va="top", fontsize=8,
        )

        # Orthographic projection keeps a link's on-screen length independent
        # of its depth; _apply_limits sets the equal-mm box aspect per view.
        set_proj_type = getattr(ax, "set_proj_type", None)
        if callable(set_proj_type):
            set_proj_type("ortho")
        ax.set_axis_off()

    def clear(self) -> None:
        """Blank the canvas and rebuild the reusable artists."""
        self._limits = None
        self._build()

    def draw_pick_place(
        self,
        zones: Sequence | None = None,
        ball: CartesianPoint | None = None,
        ball_radius: float | None = None,
    ) -> bool:
        """Show optional pick/drop zones and the ball marker.

        Pass ``zones`` once (or whenever they change); their surfaces are built
        into the axes, so only the ball moves per frame.  ``ball_radius`` lets
        each run draw its own randomly sized sphere.  Returns True when the
        axes had to be rebuilt, meaning the caller should redraw the arm.
        """
        if ball_radius is not None:
            self.ball_radius = float(ball_radius)
        rebuilt = False
        if zones is not None:
            updated = tuple(zones)
            if updated != self._pick_place_zones:
                self._pick_place_zones = updated
                self._limits = None
                self._build()
                rebuilt = True
        if ball is None:
            self._ball.set_visible(False)
        else:
            radius = self.ball_radius
            cx, cy, cz = ball.x, ball.y, ball.z
            verts = tuple(
                tuple((cx + radius * x, cy + radius * y, cz + radius * z)
                      for x, y, z in quad)
                for quad in self._unit_ball_verts
            )
            self._ball.set_verts(verts)
            self._ball_verts = verts
            self._ball.set_visible(True)
        return rebuilt

    @staticmethod
    def _arrays(points: Sequence[CartesianPoint]) -> Tuple[np.ndarray, ...]:
        points = tuple(points)
        return (
            np.asarray([p.x for p in points], dtype=float),
            np.asarray([p.y for p in points], dtype=float),
            np.asarray([p.z for p in points], dtype=float),
        )

    @classmethod
    def _joined_arrays(cls, groups) -> Tuple[np.ndarray, ...]:
        """Several polylines in one artist, separated by NaNs."""
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for group in groups:
            points = tuple(group)
            if not points:
                continue
            x, y, z = cls._arrays(points)
            xs.extend(x.tolist())
            ys.extend(y.tolist())
            zs.extend(z.tolist())
            xs.append(np.nan)
            ys.append(np.nan)
            zs.append(np.nan)
        return (
            np.asarray(xs, dtype=float),
            np.asarray(ys, dtype=float),
            np.asarray(zs, dtype=float),
        )

    @staticmethod
    def _grid_ticks(lo: float, hi: float) -> Tuple[float, ...]:
        """Fixed 300 mm world ticks, including zero when it is visible."""
        return _world_grid_ticks(lo, hi)

    def _draw_grid(self, limits, grid_span: float | None = None) -> None:
        """Grid on the X=0, Y=0 and Z=0 planes, meeting at the robot base."""
        (xlo, xhi), (ylo, yhi), (zlo, zhi) = limits
        xs = self._grid_ticks(xlo, xhi)
        ys = self._grid_ticks(ylo, yhi)
        zs = self._grid_ticks(zlo, zhi)
        x0 = 0.0 if xlo <= 0.0 <= xhi else xlo
        y0 = 0.0 if ylo <= 0.0 <= yhi else ylo
        z0 = 0.0 if zlo <= 0.0 <= zhi else zlo
        segments: list[Tuple[CartesianPoint, CartesianPoint]] = []
        for x in xs:
            segments.append((CartesianPoint(x, ylo, z0), CartesianPoint(x, yhi, z0)))
            segments.append((CartesianPoint(x, y0, zlo), CartesianPoint(x, y0, zhi)))
        for y in ys:
            segments.append((CartesianPoint(xlo, y, z0), CartesianPoint(xhi, y, z0)))
            segments.append((CartesianPoint(x0, y, zlo), CartesianPoint(x0, y, zhi)))
        for z in zs:
            segments.append((CartesianPoint(xlo, y0, z), CartesianPoint(xhi, y0, z)))
            segments.append((CartesianPoint(x0, ylo, z), CartesianPoint(x0, yhi, z)))
        self._grid.set_data_3d(*self._joined_arrays(segments))

    def _draw_axis_guides(self, limits, grid_span: float | None = None) -> None:
        """Keep the coloured X/Y/Z guides a fixed, 300 mm-rounded length."""
        if grid_span is None:
            guide_length = max(min(hi - lo for lo, hi in limits), 1.0) * 0.35
        else:
            guide_length = (
                max(1, round(grid_span * 0.35 / GRID_STEP_MM)) * GRID_STEP_MM
            )

        def endpoint_length(pair) -> float:
            _, high = pair
            return guide_length if high > guide_length else high * 0.85

        endpoints = (
            CartesianPoint(endpoint_length(limits[0]), 0.0, 0.0),
            CartesianPoint(0.0, endpoint_length(limits[1]), 0.0),
            CartesianPoint(0.0, 0.0, endpoint_length(limits[2])),
        )
        for artist, endpoint in zip(self._axis_guides, endpoints):
            artist.set_data_3d(
                [0.0, endpoint.x], [0.0, endpoint.y], [0.0, endpoint.z]
            )

        def inside(value: float, pair, margin_fraction: float = 0.03) -> float:
            low, high = pair
            margin = (high - low) * margin_fraction
            return min(max(value, low + margin), high - margin)

        for axis, (artist, endpoint) in enumerate(zip(self._axis_labels, endpoints)):
            coordinates = [0.0, 0.0, 0.0]
            coordinates[axis] = inside(
                (endpoint.x, endpoint.y, endpoint.z)[axis] * 1.04,
                limits[axis],
            )
            _set_text_position_3d(
                artist, cast(Tuple[float, float, float], tuple(coordinates))
            )

    def _draw_grid_tick_labels(self, limits, grid_span: float | None = None) -> None:
        """Refresh the numeric grid labels so zoom level is visible."""
        (xlo, xhi), (ylo, yhi), (zlo, zhi) = limits
        x0 = 0.0 if xlo <= 0.0 <= xhi else xlo
        y0 = 0.0 if ylo <= 0.0 <= yhi else ylo
        z0 = 0.0 if zlo <= 0.0 <= zhi else zlo
        capacity = len(self._tick_labels["x"])

        def labelled(ticks):
            # Grid lines are always 300 mm apart; only the labels near the arm
            # origin are shown when the view contains more ticks than artists.
            if len(ticks) <= capacity:
                return ticks
            nearest = sorted(ticks, key=lambda value: (abs(value), value))[:capacity]
            return tuple(sorted(nearest))

        tick_sets = (
            ("x", labelled(self._grid_ticks(xlo, xhi)),
             lambda value: (value, ylo, z0)),
            ("y", labelled(self._grid_ticks(ylo, yhi)),
             lambda value: (xlo, value, z0)),
            ("z", labelled(self._grid_ticks(zlo, zhi)),
             lambda value: (xlo, ylo, value)),
        )
        for axis, ticks, position in tick_sets:
            artists = self._tick_labels[axis]
            for index, artist in enumerate(artists):
                if index >= len(ticks):
                    artist.set_visible(False)
                    continue
                value = ticks[index]
                artist.set_text(f"{value:.0f}")
                _set_text_position_3d(artist, position(value))
                artist.set_visible(True)

    def draw(self, angles: JointAngles, target: CartesianPoint | None = None,
             opening: float | None = None, fixed_limits=None,
             grid_span: float | None = None) -> list:
        """Repaint the arm without recreating artists; return the plot points.

        ``grid_span`` is the unzoomed view span.  Pass it from a zooming GUI so
        the X/Y/Z guides snap to a stable 300 mm length; the grid itself is
        always a fixed 300 mm world scale.
        """
        plot_points = _plot_points_for_pose(angles, self.cfg, opening, target)
        limits = fixed_limits
        if limits is None:
            limits = animation_limits((angles,), self.cfg, opening, target)
        reference_span = (
            grid_span if grid_span is not None
            else getattr(self, "grid_span", None)
        )
        if limits != self._limits or reference_span != self._grid_span:
            _apply_limits(self.ax, limits)
            self._limits = limits
            self._grid_span = reference_span
            self._draw_grid(limits, reference_span)
            self._draw_axis_guides(limits, reference_span)
            self._draw_grid_tick_labels(limits, reference_span)

        a_rad = JointAngles(
            _to_rad(angles.theta_base), _to_rad(angles.joint1),
            _to_rad(angles.joint2), _to_rad(angles.joint3), angles.gripper_roll,
        )
        base, joint1_pos, joint2_pos, joint3, gripper_mount = _fk_parts(
            a_rad.theta_base, a_rad.joint1, a_rad.joint2, a_rad.joint3, self.cfg
        )
        gripper = _gripper_pose(
            a_rad.theta_base, a_rad.joint1, a_rad.joint2, a_rad.joint3,
            self.cfg, opening, angles.gripper_roll,
        )
        wrist_roll = CartesianPoint(
            joint3.x + L3_PITCH_TO_ROLL_MM * gripper.axis[0],
            joint3.y + L3_PITCH_TO_ROLL_MM * gripper.axis[1],
            joint3.z + L3_PITCH_TO_ROLL_MM * gripper.axis[2],
        )
        chain = [
            base, joint1_pos, joint2_pos, joint3, wrist_roll, gripper_mount,
        ]
        link_verts = []
        for start, end in zip(chain, chain[1:]):
            link_verts.extend(
                _tube_segment_verts(
                    start, end, LINK_RADIUS_MM, LINK_TUBE_SIDES
                )
            )
        self._link_tube_verts = tuple(link_verts)
        self._link_tubes.set_verts(self._link_tube_verts)
        self._link_tubes.set_visible(bool(self._link_tube_verts))
        self._link_tubes.set_alpha(1.0)
        # Keep the invisible centreline artist in sync for older callers.
        self._chain.set_data_3d(*self._arrays(chain[1:]))
        self._joints.set_data_3d(
            *self._arrays([joint1_pos, joint2_pos, joint3, wrist_roll])
        )

        # 3D joint hubs (pitch hubs + wrist-roll collar) for clearer mechanics.
        joint_centers = [joint1_pos, joint2_pos, joint3, wrist_roll]
        joint_axes = [
            (-math.sin(a_rad.theta_base), math.cos(a_rad.theta_base), 0.0),  # J1 pitch axis
            (-math.sin(a_rad.theta_base), math.cos(a_rad.theta_base), 0.0),  # J2
            (-math.sin(a_rad.theta_base), math.cos(a_rad.theta_base), 0.0),  # J3
            gripper.axis,  # wrist roll
        ]
        joint_lengths = [28.0, 26.0, 24.0, 20.0]
        for (hub, radius), center, axis, length in zip(self._joint_hubs, joint_centers, joint_axes, joint_lengths):
            verts = _tube_segment_verts(
                CartesianPoint(center.x - axis[0] * length / 2.0, center.y - axis[1] * length / 2.0, center.z - axis[2] * length / 2.0),
                CartesianPoint(center.x + axis[0] * length / 2.0, center.y + axis[1] * length / 2.0, center.z + axis[2] * length / 2.0),
                radius,
                14,
            )
            hub.set_verts(verts)
            hub.set_visible(True)
            hub.set_alpha(1.0)
        paths = gripper.finger_paths or tuple(
            (gripper_mount, tip) for tip in gripper.fingertips
        )
        self._finger_paths.set_data_3d(*self._joined_arrays(paths))
        self._finger_tips.set_data_3d(*self._arrays(gripper.fingertips))
        closure = self.cfg.gripper_opening if opening is None else opening
        self._finger_tube_verts = tuple(
            face
            for finger_faces in _cad_finger_faces_world(
                gripper, a_rad.theta_base, closure
            )
            for face in finger_faces
        )
        self._finger_tubes.set_verts(self._finger_tube_verts)
        self._finger_tubes.set_visible(bool(self._finger_tube_verts))
        self._finger_tubes.set_alpha(1.0)

        # Lightweight visual connector between wrist roll and gripper mount.
        sleeve_start = wrist_roll
        sleeve_end = gripper_mount
        self._wrist_sleeve_verts = tuple(_tube_segment_verts(sleeve_start, sleeve_end, 20.0, 10))
        self._wrist_sleeve.set_verts(self._wrist_sleeve_verts)
        self._wrist_sleeve.set_visible(True)
        self._wrist_sleeve.set_alpha(1.0)

        self._grip.set_data_3d(*self._arrays([gripper.grip_point]))
        if target is not None:
            self._target.set_data_3d(*self._arrays([gripper_mount, target]))
            self._target.set_visible(True)
        else:
            self._target.set_visible(False)

        self._title.set_text(
            f"L0={self.cfg.l0:g}  L1={self.cfg.l1:g}  "
            f"L2={self.cfg.l2:g}  L3={self.cfg.l3:g}  "
            f"Lf={self.cfg.finger_length:g} mm\n"
            f"base yaw {angles.theta_base:6.2f}  joint1 {angles.joint1:6.2f}  "
            f"joint2 {angles.joint2:6.2f}  joint3 {angles.joint3:6.2f}  "
            f"gripper_roll {angles.joint4:6.2f} (deg)  opening={gripper.opening:.2f}"
        )
        return plot_points


def draw_robot(
    ax,
    angles: JointAngles,
    config: RobotConfig = DEFAULT_CONFIG,
    target: CartesianPoint | None = None,
    opening: float | None = None,
    fixed_limits=None,
    grid_span: float | None = None,
) -> list:
    """Draw the arm, fingers, palm and optional target onto an existing
    3D ``Axes`` (degrees in).  Shared by the CLI and the tkinter GUI so both
    render identically. Returns the key ``plot_points`` used for auto limits.
    """
    return RobotView(ax, config, grid_span=grid_span).draw(
        angles, target, opening, fixed_limits
    )


def _new_3d_axes(figsize=(8, 7)):
    """Fresh matplotlib figure + empty 3D axes (lazy-imports matplotlib)."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

    fig = plt.figure(figsize=figsize)
    return fig, fig.add_subplot(111, projection="3d")


def plot_robot(
    angles: JointAngles,
    config: RobotConfig = DEFAULT_CONFIG,
    target: CartesianPoint | None = None,
    opening: float | None = None,
) -> None:
    """3D plot of the arm and simulated gripper in its OWN window (blocks)."""
    import matplotlib.pyplot as plt

    fig, ax = _new_3d_axes()
    draw_robot(ax, angles, config, target, opening)
    plt.show()


def interpolate_joints(
    from_angles: JointAngles,
    to_angles: JointAngles,
    frames: int = 60,
) -> Tuple[JointAngles, ...]:
    """Joint-space interpolation between two poses (degrees in/out).

    Linear joint movement on a single shared cubic ease-in-out progress
    parameter (arm accelerates out of ``from``, cruises, eases into ``to``).
    ``theta_base`` takes the SHORTEST angular path (170 -> -170 sweeps
    through 180).  Returns exactly ``frames`` poses with
    ``poses[0] == from_angles`` and ``poses[-1] == to_angles``.
    """
    if frames < 2:
        raise ValueError(f"frames must be >= 2, got {frames}.")
    base_delta = math.degrees(_wrap_angle(math.radians(to_angles.theta_base - from_angles.theta_base)))
    roll_delta = math.degrees(_wrap_angle(math.radians(to_angles.joint4 - from_angles.joint4)))
    j1_delta = to_angles.joint1 - from_angles.joint1
    j2_delta = to_angles.joint2 - from_angles.joint2
    j3_delta = to_angles.joint3 - from_angles.joint3

    poses = []
    for k in range(frames):
        t = k / (frames - 1)
        ease = t * t * (3.0 - 2.0 * t)  # smoothstep ease-in-out
        base = from_angles.theta_base + base_delta * ease
        roll = from_angles.joint4 + roll_delta * ease
        if 0 < k < frames - 1:
            # Keep intermediate poses in (-180, 180] so the label/limits stay
            # canonical; the ±180 seam is visually continuous (arm is periodic).
            base = math.degrees(_wrap_angle(math.radians(base)))
            roll = math.degrees(_wrap_angle(math.radians(roll)))
        elif k == frames - 1:
            base = to_angles.theta_base  # exact endpoint (unwrapped equals it mod 360)
            roll = to_angles.joint4
        poses.append(
            JointAngles(
                base,
                from_angles.joint1 + j1_delta * ease,
                from_angles.joint2 + j2_delta * ease,
                from_angles.joint3 + j3_delta * ease,
                roll,
            )
        )
    return tuple(poses)


def interpolate_opening(
    from_opening: float,
    to_opening: float,
    frames: int = 60,
) -> Tuple[float, ...]:
    """Gripper closure on the same ease-in-out curve as interpolate_joints.

    Closed-form grip opening is a *tool setting*, not a joint, but the fingers
    are still actuated, so they should open/close in step with the arm rather
    than snap.  This returns exactly ``frames`` values with
    ``values[0] == from_opening`` and ``values[-1] == to_opening``; pass the
    matching ``frames`` to :func:`interpolate_joints` so the two line up 1:1.
    """
    if frames < 2:
        raise ValueError(f"frames must be >= 2, got {frames}.")
    values = []
    for k in range(frames):
        t = k / (frames - 1)
        ease = t * t * (3.0 - 2.0 * t)  # smoothstep ease-in-out
        values.append(from_opening + (to_opening - from_opening) * ease)
    values[0] = from_opening
    values[-1] = to_opening
    return tuple(values)


def plot_animation(
    from_angles: JointAngles,
    to_angles: JointAngles,
    config: RobotConfig = DEFAULT_CONFIG,
    opening: float | None = None,
    target: CartesianPoint | None = None,
    frames: int = VIZ_ANIM_FRAMES,
    interval: int = VIZ_ANIM_FRAME_MS,
    from_opening: float | None = None,
) -> None:
    """Animate a smooth joint-space transition in its OWN window (blocks).

    One persistent :class:`RobotView` is reused for every frame; rebuilding the
    3D axes per frame was the cause of the old stutter.

    ``opening`` is the target grip opening; pass ``from_opening`` to ramp the
    fingers from their current opening to it. The 3D axes are pinned to
    ``animation_limits(...)`` so the view never re-scales while the arm moves.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    poses = interpolate_joints(from_angles, to_angles, frames)
    target_opening = config.gripper_opening if opening is None else opening
    start_opening = target_opening if from_opening is None else from_opening
    openings = interpolate_opening(start_opening, target_opening, frames)

    fig, ax = _new_3d_axes()
    view = RobotView(ax, config)
    # Whole-trajectory limits so the axes never re-scale while the arm moves.
    limits = animation_limits(poses, config, openings, target)

    def draw_frame(k: int) -> list:
        view.draw(poses[k], target, openings[k], limits)
        return list(ax.collections) + list(ax.lines)

    anim = FuncAnimation(fig, draw_frame, frames=frames, interval=interval,
                         blit=False, cache_frame_data=False, repeat=False)
    # Keep references so neither the animation nor its artists are collected
    # mid-play. ``plt.show()`` blocks until the window is closed.
    setattr(fig, "_dume_anim", anim)
    setattr(fig, "_dume_view", view)
    plt.show()


# =====================================================================
# 11. ROBOT ARM FACADE (class-based usage for later integration)
# =====================================================================


class RobotArm:
    """Object-oriented facade binding a specific ``RobotConfig`` so callers
    (soon the Arduino/AI layers) never pass ``config`` to every call."""

    def __init__(self, config: RobotConfig = DEFAULT_CONFIG) -> None:
        self.config = config

    l0 = property(lambda s: s.config.l0)
    l1 = property(lambda s: s.config.l1)
    l2 = property(lambda s: s.config.l2)
    l3 = property(lambda s: s.config.l3)
    stem_angle = property(lambda s: s.config.wrist_stem_angle)

    def forward_kinematics(
        self, theta_base: float, joint1: float, joint2: float, joint3: float,
        opening: float | None = None, gripper_roll: float = 0.0,
    ) -> CartesianPoint:
        return forward_kinematics(
            theta_base, joint1, joint2, joint3, self.config, opening, gripper_roll
        )

    def inverse_kinematics(
        self, x: float, y: float, z: float, joint2_up: bool = True,
        opening: float | None = None, joint3: float | str = -60.0,
        gripper_roll: float = 0.0,
    ) -> JointAngles:
        return inverse_kinematics(
            x, y, z, joint2_up=joint2_up, config=self.config,
            opening=opening, joint3=joint3, gripper_roll=gripper_roll,
        )

    def is_reachable(
        self, x: float, y: float, z: float, joint3: float = -60.0,
        opening: float | None = None,
    ) -> bool:
        return is_reachable(
            x, y, z, self.config, math.radians(joint3), opening
        )

    def check_joint_limits(
        self, theta_base: float, joint1: float, joint2: float, joint3: float,
        gripper_roll: float = 0.0,
    ) -> bool:
        return check_joint_limits(
            theta_base, joint1, joint2, joint3, self.config, gripper_roll
        )

    def gripper_pose(
        self, theta_base: float, joint1: float, joint2: float, joint3: float,
        opening: float | None = None, gripper_roll: float = 0.0,
    ) -> FingerGripper:
        return gripper_pose(
            theta_base, joint1, joint2, joint3, self.config, opening, gripper_roll
        )

    def plot(self, angles: JointAngles, target: CartesianPoint | None = None, opening=None) -> None:
        plot_robot(angles, self.config, target, opening)

    def verify(self, n_samples: int = 20, opening=None) -> Tuple[float, int, int]:
        return verify_fk_ik(n_samples, self.config, opening)


# =====================================================================
# 12-13. CLI AND main()
# =====================================================================


def _prompt_float(prompt: str) -> float:
    """Read a float from stdin, re-prompting until a valid number is given."""
    while True:
        raw = input(prompt).strip()
        try:
            return float(raw)
        except ValueError:
            print(f"  Invalid number: {raw!r}. Please enter a number (e.g. 45.0).")


def _prompt_angles() -> JointAngles:
    tb = _prompt_float("  theta_base     (deg): ")
    ts = _prompt_float("  joint1         (deg): ")
    te = _prompt_float("  joint2         (deg): ")
    tj = _prompt_float("  joint3         (deg): ")
    roll = _prompt_float("  joint4 / wrist roll (deg): ")
    return JointAngles(tb, ts, te, tj, roll)


def _prompt_xyz() -> CartesianPoint:
    x = _prompt_float("  x (mm): ")
    y = _prompt_float("  y (mm): ")
    z = _prompt_float("  z (mm): ")
    return CartesianPoint(x, y, z)


def _prompt_opening(config: RobotConfig) -> float | None:
    """Ask for a gripper closure; blank/enter keeps the config default."""
    raw = input(
        f"  gripper closure 0..1 (0 open, 1 closed; default "
        f"{config.gripper_opening:g}, Enter = default): "
    ).strip()
    if raw == "":
        return None
    return float(raw)


def _prompt_frames(default: int = VIZ_ANIM_FRAMES) -> int:
    """Ask for the animation frame count; blank/enter keeps the default."""
    raw = input(f"  animation frames (default {default}, Enter = default): ").strip()
    if raw == "":
        return default
    try:
        n = int(raw)
    except ValueError:
        print(f"  Invalid integer: {raw!r}. Using {default}.")
        return default
    return max(2, n)


JOINT3_MODES: Tuple[str, ...] = ("auto", "down")


def _parse_joint3_mode(raw: str) -> float | str:
    """Parse a joint3 entry: blank -> the -60 deg default, a number, or a mode
    string from :data:`JOINT3_MODES` (``auto`` / ``down``).  Shared by the CLI
    prompt and the GUI so both accept the same vocabulary."""
    raw = raw.strip()
    if raw == "":
        return -60.0
    lowered = raw.lower()
    if lowered in JOINT3_MODES:
        return lowered
    try:
        return float(raw)
    except ValueError:
        raise ValueError(
            f"Invalid joint3 {raw!r}: enter degrees, or one of {', '.join(JOINT3_MODES)}."
        )


def _prompt_ik_target(config: RobotConfig, current_roll: float = 0.0):
    """Shared options 2/5/7 block: target XYZ + elbow mode + opening + joint3 + roll -> IK.

    Returns ``(p, joint2_up, opening, angles)`` or ``None`` when the input
    is rejected (an ERROR/note was already printed).
    """
    p = _prompt_xyz()
    joint2_up = input("  joint2 pose [up/down] (up): ").strip().lower() != "down"
    joint3_str = input("  joint3 (deg, 'auto', or 'down' for a straight-down wrist) (-60): ").strip()
    try:
        joint3 = _parse_joint3_mode(joint3_str)
    except ValueError as exc:
        print(f"\n  ERROR: {exc}")
        return None
    roll_raw = input(
        f"  joint4 / wrist roll (deg, default {current_roll:g}, Enter = current): "
    ).strip()
    try:
        gripper_roll = current_roll if roll_raw == "" else float(roll_raw)
    except ValueError:
        print(f"\n  ERROR: invalid joint4 {roll_raw!r}; enter degrees.")
        return None
    opening = _prompt_opening(config)

    # Reachability can only be pre-checked once joint3 is a concrete angle.
    if not isinstance(joint3, str) and not is_reachable(
        p.x, p.y, p.z, config, math.radians(joint3), opening
    ):
        print("\n  ERROR: target is outside the geometric workspace.")
        return None
    try:
        a = inverse_kinematics(
            p.x, p.y, p.z, joint2_up=joint2_up, config=config, opening=opening,
            joint3=joint3, gripper_roll=gripper_roll,
        )
    except ValueError as exc:
        print(f"\n  ERROR: {exc}")
        return None
    return p, joint2_up, opening, a


MENU = """
================================
       DUM-E 5-DOF ROBOT
================================

1. Forward Kinematics
2. Inverse Kinematics
3. Check Reachability
4. Visualize From Joint Angles
5. Visualize From XYZ Target
6. Run FK -> IK Verification
7. Animate To Target (smooth)
8. Exit
================================
"""


def cli(config: RobotConfig = DEFAULT_CONFIG) -> None:
    """Text menu driving the kinematics + visualization stages."""
    last_angles = HOME_ANGLES  # pose the animation transitions FROM
    last_opening = config.gripper_opening  # opening the animation transitions FROM
    while True:
        print(MENU)
        choice = input("Select option: ").strip()

        if choice == "1":  # Forward Kinematics
            a = _prompt_angles()
            opening = _prompt_opening(config)
            p = forward_kinematics(
                a.theta_base, a.joint1, a.joint2, a.joint3,
                config=config, opening=opening, gripper_roll=a.gripper_roll,
            )
            last_angles = a
            last_opening = config.gripper_opening if opening is None else opening
            print(
                f"\n  Grip point: x={p.x:.3f} mm, y={p.y:.3f} mm, z={p.z:.3f} mm  "
                f"(opening {config.gripper_opening if opening is None else opening:.3f})"
            )
            gp = gripper_pose(
                a.theta_base, a.joint1, a.joint2, a.joint3,
                config=config, opening=opening, gripper_roll=a.gripper_roll,
            )
            for k, tip in enumerate(gp.fingertips):
                print(
                    f"  Finger {k + 1} tip: x={tip.x:.3f} mm, y={tip.y:.3f} mm, "
                    f"z={tip.z:.3f} mm"
                )

        elif choice == "2":  # Inverse Kinematics
            got = _prompt_ik_target(config, last_angles.gripper_roll)
            if got is None:
                continue
            _, joint2_up, _, a = got
            hits = check_joint_limits(
                a.theta_base, a.joint1, a.joint2, a.joint3, config, a.gripper_roll
            )
            print(
                f"\n  theta_base={a.theta_base:8.3f} deg\n"
                f"  joint1={a.joint1:8.3f} deg\n"
                f"  joint2={a.joint2:8.3f} deg\n"
                f"  joint3={a.joint3:8.3f} deg\n"
                f"  joint4={a.joint4:8.3f} deg"
            )
            print(f"  within joint limits: {'yes' if hits else 'NO — out of range'}")

        elif choice == "3":  # Check Reachability
            p = _prompt_xyz()
            joint3 = _prompt_float("  joint3         (deg): ")
            opening = _prompt_opening(config)
            if is_reachable(p.x, p.y, p.z, config, math.radians(joint3), opening):
                print("\n  REACHABLE (geometrically), manipulator limits may still apply.")
            else:
                print("\n  UNREACHABLE for this arm.")

        elif choice == "4":  # Visualize From Joint Angles
            a = _prompt_angles()
            opening = _prompt_opening(config)
            p = forward_kinematics(a.theta_base, a.joint1, a.joint2, a.joint3, config, opening)
            print(f"\n  Grip point: x={p.x:.3f} mm, y={p.y:.3f} mm, z={p.z:.3f} mm")
            if not check_joint_limits(
                a.theta_base, a.joint1, a.joint2, a.joint3, config, a.gripper_roll
            ):
                print("  NOTE: angles exceed configured joint limits.")
            last_angles = a
            last_opening = config.gripper_opening if opening is None else opening
            plot_robot(a, config=config, opening=opening)

        elif choice == "5":  # Visualize From XYZ Target
            got = _prompt_ik_target(config, last_angles.gripper_roll)
            if got is None:
                continue
            p, joint2_up, opening, a = got
            print(
                f"\n  IK result: base={a.theta_base:.3f}, joint1={a.joint1:.3f}, "
                f"joint2={a.joint2:.3f}, joint3={a.joint3:.3f}, "
                f"joint4={a.joint4:.3f} (deg)"
            )
            rebuilt = forward_kinematics(
                a.theta_base, a.joint1, a.joint2, a.joint3, config, opening
            )
            print(
                f"  FK(recomputed): x={rebuilt.x:.3f}, y={rebuilt.y:.3f}, z={rebuilt.z:.3f} mm"
            )
            if not check_joint_limits(
                a.theta_base, a.joint1, a.joint2, a.joint3, config, a.gripper_roll
            ):
                print("  NOTE: solution exceeds configured joint limits.")
            last_angles = a
            last_opening = config.gripper_opening if opening is None else opening
            plot_robot(a, config=config, target=p, opening=opening)

        elif choice == "6":  # Verification
            opening = _prompt_opening(config)
            verify_fk_ik(config=config, opening=opening)

        elif choice == "7":  # Animate To Target
            got = _prompt_ik_target(config, last_angles.gripper_roll)
            if got is None:
                continue
            p, _, opening, a = got
            target_opening = config.gripper_opening if opening is None else opening
            frames = _prompt_frames()
            poses_same = all(
                abs(getattr(last_angles, f) - getattr(a, f)) < 1e-3
                for f in ("theta_base", "joint1", "joint2", "joint3", "gripper_roll")
            )
            if poses_same and abs(last_opening - target_opening) < 1e-6:
                print("\n  NOTE: start and target poses are identical - nothing to animate.")
                continue
            print(
                f"\n  Animating transition:"
                f"\n    start  base={last_angles.theta_base:8.3f}  "
                f"joint1={last_angles.joint1:8.3f}  joint2={last_angles.joint2:8.3f}  "
                f"joint3={last_angles.joint3:8.3f}  joint4={last_angles.joint4:8.3f} deg"
                f"  opening={last_opening:.3f}"
                f"\n    target base={a.theta_base:8.3f}  "
                f"joint1={a.joint1:8.3f}  joint2={a.joint2:8.3f}  "
                f"joint3={a.joint3:8.3f}  joint4={a.joint4:8.3f} deg"
                f"  opening={target_opening:.3f}"
            )
            if not check_joint_limits(
                a.theta_base, a.joint1, a.joint2, a.joint3, config, a.gripper_roll
            ):
                print("  NOTE: target pose exceeds configured joint limits.")
            plot_animation(
                last_angles, a, config=config, opening=opening, target=p, frames=frames,
                from_opening=last_opening,
            )
            last_angles = a
            last_opening = target_opening

        elif choice == "8":  # Exit
            print("Goodbye.")
            break

        else:
            print("Unknown option. Try 1-8.")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()