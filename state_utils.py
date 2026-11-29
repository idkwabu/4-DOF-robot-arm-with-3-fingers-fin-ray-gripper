"""Shared conversion from persisted robot state to renderer joint angles.

The GUI host and the keyboard simulator both keep six values in state files.
This module owns the small mapping from those values to ``JointAngles`` so the
two front ends cannot drift apart.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

BASE_DIR = Path(__file__).resolve().parent
MOVEMENTS_DIR = BASE_DIR / "movements"
for _directory in (BASE_DIR, MOVEMENTS_DIR):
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
