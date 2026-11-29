"""Shared visualization pose-input helpers for the Tk arm windows.

The two arm GUIs keep their own panels and mode fallbacks, but the XYZ branch
that turns typed fields into IK arguments is identical apart from injected
parsers and solvers.  This module owns that branch; the app methods stay thin
wrappers so tests can keep calling them directly.
"""
from __future__ import annotations

from typing import Any, Callable, Optional


def resolve_xyz_pose(
    x: float,
    y: float,
    z: float,
    *,
    j3_text: str,
    opening: Optional[float],
    roll_text: str,
    current_roll: float,
    joint2_up: bool,
    config: Any,
    inverse_kinematics: Callable[..., Any],
    point_factory: Callable[[float, float, float], Any],
    parse_joint3: Callable[[str], Any],
) -> tuple[Any, Any, Optional[float]]:
    """Solve an XYZ panel entry and return ``(angles, target, opening)``."""
    joint3 = parse_joint3(j3_text)
    roll = float(roll_text) if roll_text else current_roll
    target = point_factory(x, y, z)
    angles = inverse_kinematics(
        x, y, z, joint2_up=joint2_up, config=config, opening=opening,
        joint3=joint3, gripper_roll=roll,
    )
    return angles, target, opening
