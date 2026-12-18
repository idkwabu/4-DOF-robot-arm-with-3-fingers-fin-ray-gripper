"""Legacy Dum-E kinematics and renderer adapters over the shared robot library.

``Dum-E.py`` re-exports these names so the original single-file API, launchers
and tests keep working.  New code should import the canonical implementations
from ``movements.robot_arm`` instead.
"""
from __future__ import annotations

import math
import random
import sys
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

BASE_DIR = Path(__file__).resolve().parent
MOVEMENTS_DIR = BASE_DIR / "movements"
for _directory in (BASE_DIR, MOVEMENTS_DIR):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import robot_arm as ra  # noqa: E402
from gui.view_limits import Limits, origin_centered_limits  # noqa: E402


class RobotConfig(ra.RobotConfig):
    """Shared config with legacy Dum-E keyword names.

    The old single-file app called the finger settings ``finger_count``,
    ``finger_spread`` and ``finger_curl``.  Translating here keeps launchers
    such as ``Dum-E-2finger.py`` unchanged while the library stays canonical.
    """

    def __init__(self, **kwargs: Any) -> None:
        aliases = {
            "finger_count": "gripper_fingers",
            "finger_spread": "finger_opening_deg",
            "finger_curl": "finger_curl_deg",
        }
        translated = {aliases.get(key, key): value for key, value in kwargs.items()}
        translated.setdefault("l0", ra.L0)
        translated.setdefault("l1", ra.L1)
        translated.setdefault("l2", ra.L2)
        translated.setdefault("l3", ra.L3)
        translated.setdefault("wrist_stem_angle", ra.WRIST_STEM_ANGLE)
        translated.setdefault("gripper_fingers", ra.GRIPPER_FINGERS)
        translated.setdefault("finger_length", ra.FINGER_LENGTH)
        translated.setdefault("finger_opening_deg", ra.FINGER_OPENING_DEG)
        translated.setdefault("finger_curl_deg", ra.FINGER_CURL_DEG)
        translated.setdefault("gripper_opening", ra.GRIPPER_OPENING)
        translated.setdefault("joint_limits", dict(ra.JOINT_LIMITS))
        super().__init__(**translated)


JointAngles = ra.JointAngles
CartesianPoint = ra.CartesianPoint


class RobotView(ra.RobotView):
    """Shared renderer with Dum-E's original ``(angles, opening, target)`` order."""

    def draw(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        angles: JointAngles,
        opening: float | None = None,
        target: CartesianPoint | None = None,
        fixed_limits: Limits | None = None,
        grid_span: float | None = None,
    ) -> list:
        if fixed_limits is None:
            fixed_limits = animation_limits((angles,), opening, target, self.cfg)
        return super().draw(
            angles, target=target, opening=opening, fixed_limits=fixed_limits,
            grid_span=grid_span,
        )


FINGER_LENGTH = ra.FINGER_LENGTH
GRIP_DEPTH = ra.GRIP_DEPTH
BASE_RADIUS_MM = ra.BASE_RADIUS_MM
VIZ_ANIM_FRAME_MS = ra.VIZ_ANIM_FRAME_MS
POSITION_TOLERANCE_MM = 0.5

CONFIG = RobotConfig()


def check_joint_limits(angles: JointAngles, config: ra.RobotConfig = CONFIG) -> bool:
    return ra.check_joint_limits(
        angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
        config, angles.joint4,
    )


def _require_limits(angles: JointAngles, config: ra.RobotConfig = CONFIG) -> None:
    if not check_joint_limits(angles, config):
        raise ValueError(
            "The solution leaves a joint outside its range: "
            f"base {angles.theta_base:.2f}, joint1 {angles.joint1:.2f}, "
            f"joint2 {angles.joint2:.2f}, joint3 {angles.joint3:.2f}, "
            f"joint4 {angles.joint4:.2f}."
        )


def forward_kinematics(
    angles: JointAngles, opening: float | None = 0.0,
    config: ra.RobotConfig = CONFIG,
) -> CartesianPoint:
    """World position of the grip point for a pose."""
    _require_limits(angles, config)
    return ra.forward_kinematics(
        angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
        config=config, opening=opening, gripper_roll=angles.joint4,
    )


def gripper_pose(
    angles: JointAngles, opening: float | None = 0.0,
    config: ra.RobotConfig = CONFIG,
) -> ra.FingerGripper:
    """Every joint origin, the tool axis and the fingertips for a pose."""
    _require_limits(angles, config)
    pose = ra.gripper_pose(
        angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
        config=config, opening=opening, gripper_roll=angles.joint4,
    )
    # The library reports spread in degrees; the old Dum-E pose reported it in
    # radians.  Keep the old contract for callers written against this file.
    return replace(pose, spread=math.radians(pose.spread))


def inverse_kinematics(
    x: float, y: float, z: float, joint2_up: bool = True,
    joint3: float | str = "auto", opening: float | None = 0.0,
    config: ra.RobotConfig = CONFIG, gripper_roll: float = 0.0,
) -> JointAngles:
    """Solve for the joint angles that put the grip point on (x, y, z)."""
    solve = lambda up: ra.inverse_kinematics(
        x, y, z, joint2_up=up, config=config, opening=opening,
        joint3=joint3, gripper_roll=gripper_roll,
    )
    if isinstance(joint3, str) and joint3.strip().lower() == "down":
        # The constrained wrist mode must also respect the joint limits and
        # retry the other elbow branch, as the original solver did.
        last = ""
        for branch in (joint2_up, not joint2_up):
            try:
                pose = solve(branch)
            except ValueError as exc:
                last = str(exc)
                continue
            if check_joint_limits(pose, config):
                return pose
        raise ValueError(
            f"No straight-down wrist pose reaches ({x:.1f}, {y:.1f}, {z:.1f}) mm "
            "within the joint limits."
            + (f" Last reason: {last}" if last else "")
        )
    pose = solve(joint2_up)
    if not check_joint_limits(pose, config):
        raise ValueError(
            f"No arm pose reaches ({x:.1f}, {y:.1f}, {z:.1f}) mm within the "
            "joint limits."
        )
    return pose


def _forearm(joint3: float, opening: float | None, config: ra.RobotConfig = CONFIG):
    """Effective forearm length and direction for a wrist angle in radians."""
    return ra.forearm_for_joint3(joint3, config, opening)


def verify_fk_ik(
    samples: int = 20, opening: float | None = 0.0,
    config: ra.RobotConfig = CONFIG,
) -> str:
    """Round-trip random poses and report the worst error in Dum-E's format."""
    if samples < 1:
        raise ValueError("samples must be at least 1.")
    limits = config.joint_limits
    rng = random.Random(7)
    worst = 0.0
    solved = 0
    for _ in range(samples):
        angles = JointAngles(
            rng.uniform(*limits["base"]),
            rng.uniform(*limits["joint1"]),
            rng.uniform(*limits["joint2"]),
            rng.uniform(*limits["joint3"]),
        )
        goal = forward_kinematics(angles, opening, config)
        _, delta = _forearm(math.radians(angles.joint3), opening, config)
        joint2_up = math.radians(angles.joint2) + delta <= 0.0
        try:
            back = inverse_kinematics(
                goal.x, goal.y, goal.z, joint2_up=joint2_up,
                opening=opening, config=config,
            )
        except ValueError:
            continue
        solved += 1
        again = forward_kinematics(back, opening, config)
        worst = max(worst, math.dist((goal.x, goal.y, goal.z), (again.x, again.y, again.z)))
    verdict = (
        "PASS"
        if solved == samples and worst <= POSITION_TOLERANCE_MM
        else "FAIL"
    )
    return (
        f"FK -> IK -> FK round trip over {samples} random poses\n"
        f"  solved            : {solved}/{samples}\n"
        f"  worst error       : {worst:.4f} mm (tolerance {POSITION_TOLERANCE_MM} mm)\n"
        f"  verdict           : {verdict}"
    )


interpolate_joints = ra.interpolate_joints
interpolate_opening = ra.interpolate_opening


def animation_limits(
    frames: Iterable[JointAngles],
    opening: float | Sequence[float] | None = 0.0,
    target: CartesianPoint | None = None,
    config: ra.RobotConfig = CONFIG,
) -> Limits:
    """Equal-aspect box enclosing every pose in a trajectory.

    The framing policy is Dum-E's own: it keeps the origin and three synthetic
    reach markers in view.  Only the points being framed come from the shared
    geometry helpers.
    """
    frames = list(frames)
    if opening is None or isinstance(opening, (int, float)):
        openings = [opening] * len(frames)
    else:
        openings = list(opening)
        if len(openings) != len(frames):
            raise ValueError(
                f"opening sequence length {len(openings)} does not match "
                f"frame count {len(frames)}."
            )
    points: list[CartesianPoint] = []
    points.extend(
        CartesianPoint(BASE_RADIUS_MM * math.cos(angle),
                       BASE_RADIUS_MM * math.sin(angle), 0.0)
        for angle in (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
    )
    for angles, op in zip(frames, openings):
        pose = gripper_pose(angles, op, config)
        points.extend([pose.joint1, pose.joint2, pose.joint3, pose.gripper_mount])
        points.extend(pose.fingertips)
        for path in pose.finger_paths:
            points.extend(path)
        points.append(forward_kinematics(angles, op, config))
    if isinstance(target, CartesianPoint):
        points.append(target)
    reach = (config.l0 + config.l1 + config.l2 + config.l3) * 0.55
    points.extend([
        CartesianPoint(reach, 0.0, 0.0),
        CartesianPoint(0.0, reach, 0.0),
        CartesianPoint(0.0, 0.0, reach),
    ])
    axes = list(zip(*[(p.x, p.y, p.z) for p in points]))
    bounds = [(min(0.0, min(axis)), max(0.0, max(axis))) for axis in axes]
    view_span = max(max(hi - lo for lo, hi in bounds) * 1.08, 300.0)
    return cast(
        Limits,
        tuple(
            ((lo + hi - view_span) / 2.0, (lo + hi + view_span) / 2.0)
            for lo, hi in bounds
        ),
    )

