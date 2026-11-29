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

L0 is a fixed 100 mm vertical link. The base yaw rotates the radial-Z arm
around +Z but cannot tilt L0. joint1 tilts L1, joint2 tilts L2 relative
to L1, and joint3 tilts L3 relative to L2.
The grip point is the on-axis centroid of the three fingertips, so forward
and inverse kinematics target the object centre.
The fifth joint, joint4 (formerly gripper_roll), rotates the finger layout
around the tool axis without changing the grip-point position.

The radial projection is signed. A folded arm can project behind the base,
in which case an IK solution may return a base azimuth shifted by 180 degrees.
The two-link radial-Z solve uses the effective forearm formed from L2, L3,
and the fingertip grip depth. Reach bounds are measured from joint1, not the
world origin. Joint limits are checked separately from geometric reachability.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Sequence, Tuple, cast

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from robot_contract import JOINT_LIMITS
from view_limits import GRID_STEP_MM, grid_ticks as _world_grid_ticks

# =====================================================================
# 2. ROBOT CONFIGURATION  (the single place robot dimensions live)
# =====================================================================

# Link lengths in millimetres.
L0: float = 100.0
L1: float = 400.0
L2: float = 300.0
L3: float = 250.0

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
FINGER_LENGTH: float = 150.0    # Lf: arc length of one rigid finger [mm]
FINGER_OPENING_DEG: float = 30.0  # how far the whole finger swings off the tool axis [deg]
# A finger is one RIGID curved bar (a talon), not a straight segment and not a
# hinged chain: its curvature never changes, and the gripper value only swings
# the whole piece about its base.  FINGER_CURL_DEG is how far it curls inward.
FINGER_CURL_DEG: float = 60.0
# Normalized closure: 0 = fully open, 1 = closed (tips meet on the tool axis).
GRIPPER_OPENING: float = 0.0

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


# Animation start pose: link 1 and link 2 straight up.  Note the gripper stem
# is still kinked by phi, so the grip point is NOT directly overhead.
HOME_ANGLES = JointAngles(0.0, 90.0, 0.0, -60.0)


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

    if abs(ax[2]) < 0.9999:
        ref = (0.0, 0.0, 1.0)
    else:
        ref = (1.0, 0.0, 0.0)
    u0 = _cross3(ax, ref)
    u0 = cast(
        Tuple[float, float, float],
        tuple(c / math.sqrt(sum(c * c for c in u0)) for c in u0),
    )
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

# Wall-clock paced animation: extra samples make motion smoother without
# making the move longer. A slow redraw skips frames instead of stretching it.
VIZ_ANIM_FRAMES = 60
VIZ_ANIM_FRAME_MS = 16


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
    """Set all three axis limits from a ``(x, y, z)`` tuple of (min, max) pairs."""
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_zlim(*limits[2])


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
    ) -> None:
        self.ax = ax
        self.cfg = config
        self.grid_span = grid_span
        self._grid_span = None
        self._limits = None
        self._build()

    def _build(self) -> None:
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

        # Origin marker, the fixed L0 column and the visual-only post below it.
        ax.plot([0], [0], [0], linestyle="None", marker="o",
                color="k", markersize=8)
        ax.text(0, 0, 0, "O", color="k", fontsize=8)
        ax.plot([0, 0], [0, 0], [0, self.cfg.l0], color="k", linewidth=5)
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
            alpha=0.45,
            linewidth=0,
            shade=False,
            label=f"base platform (R={BASE_RADIUS_MM:g} mm)",
        )

        # Numeric labels along the grid edges make the physical scale readable.
        self._tick_labels = {
            axis: [
                ax.text(0.0, 0.0, 0.0, "", color=colour, fontsize=6)
                for _ in range(self._TICK_LABELS)
            ]
            for axis, colour in (("x", "r"), ("y", "g"), ("z", "b"))
        }

        self._grid = line(color="gray", linewidth=0.6, alpha=0.35)
        self._chain = line(color="k", linewidth=4)
        self._joints = line(linestyle="None", marker="o", markersize=7,
                            color="tab:orange")
        self._finger_paths = line(color="tab:cyan", linewidth=1.6)
        self._finger_tips = line(linestyle="None", marker="o", markersize=4,
                                 color="tab:cyan")
        self._palm = line(color="dimgray", linewidth=2)
        self._grip = line(linestyle="None", marker="o", markersize=3,
                          color="tab:red")
        self._target = line(color="tab:red", linestyle=":", linewidth=1)
        self._target.set_visible(False)
        # Keep the joint readout just INSIDE the axes: ax.set_title() draws
        # above the axes and gets clipped by the tight figure margin.
        self._title = ax.text2D(
            0.5, 0.98, "", transform=ax.transAxes,
            ha="center", va="top", fontsize=8,
        )

        ax.set_box_aspect((1.0, 1.0, 1.0))
        ax.set_axis_off()

    def clear(self) -> None:
        """Blank the canvas and rebuild the reusable artists."""
        self._limits = None
        self._build()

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
        chain = [joint1_pos, joint2_pos, joint3, gripper_mount]
        self._chain.set_data_3d(*self._arrays(chain))
        self._joints.set_data_3d(*self._arrays([joint1_pos, joint2_pos, joint3]))
        paths = gripper.finger_paths or tuple(
            (gripper_mount, tip) for tip in gripper.fingertips
        )
        self._finger_paths.set_data_3d(*self._joined_arrays(paths))
        self._finger_tips.set_data_3d(*self._arrays(gripper.fingertips))

        bases = [path[0] for path in paths]
        palm_groups: list[list[CartesianPoint]] = [
            [gripper_mount, b] for b in bases
        ]
        if len(bases) >= 2:
            palm_groups.append(bases + [bases[0]])
        self._palm.set_data_3d(*self._joined_arrays(palm_groups))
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