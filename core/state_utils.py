"""Shared conversion between persisted robot state and renderer joint angles.

The GUI host, keyboard simulator and pick-place controller all keep six values
in state files.  This module owns both directions of that small mapping so the
front ends cannot drift apart on the command JSON key contract.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
MOVEMENTS_DIR = REPO_ROOT / "movements"
for _directory in (REPO_ROOT, MOVEMENTS_DIR):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import robot_arm as ra  # noqa: E402


def state_to_angles(state: Mapping[str, float]) -> ra.JointAngles:
    """Return the four arm angles and gripper roll; opening is separate."""
    return ra.JointAngles(
        theta_base=float(state["base"]),
        joint1=float(state["joint1"]),
        joint2=float(state["joint2"]),
        joint3=float(state["joint3"]),
        joint4=float(state["gripper_roll"]),
    )


def pose_from_angles(angles: ra.JointAngles, opening: float) -> dict[str, float]:
    """Return the exact six-key pose written to ``robot_state.json``."""
    return {
        "base": angles.theta_base,
        "joint1": angles.joint1,
        "joint2": angles.joint2,
        "joint3": angles.joint3,
        "gripper_roll": angles.joint4,
        "gripper": opening,
    }
