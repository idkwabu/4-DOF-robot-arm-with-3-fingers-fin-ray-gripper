"""Shared fixtures for the split pick-and-place test modules.

The tests deliberately use real IK/FK and lightweight Tk/Matplotlib fakes.  This
module keeps those imports and helpers in one place so each test file stays
focused on one layer of the feature.
"""

from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import matplotlib
import numpy as np

matplotlib.use("Agg")

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
PICK_PLACE_DEMO_DIR = PROJECT_ROOT / "pick_place_demo"
for _path in (PROJECT_ROOT, PICK_PLACE_DEMO_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from movements import pick_place as pp
from movements import robot_arm as ra
from movements.pick_place import (
    BALL_AT_DROP,
    BALL_AT_PICK,
    BALL_ATTACHED,
    BALL_RADIUS_MAX_MM,
    BALL_RADIUS_MIN_MM,
    BALL_RADIUS_MM,
    COLLISION_MARGIN_MM,
    DOWN_HOVER_RADIUS_MM,
    DROP_ZONE,
    HOME_OPENING,
    PICK_PLANE,
    PICK_PLANE_DOWN,
    Zone,
    ball_position,
    build_frames,
    build_sequence,
    hover_height,
    pose_from_waypoint,
    random_ball_radius,
    random_drop_point,
    random_points,
)

from pick_place_demo import ball_pick_place_demo as app
from pick_place_demo import pick_place_gui as gui

CONFIG = ra.DEFAULT_CONFIG
HOME_STATE = dict(gui.HOME_STATE)
HOME = ra.JointAngles(
    HOME_STATE["base"], HOME_STATE["joint1"], HOME_STATE["joint2"],
    HOME_STATE["joint3"], HOME_STATE["gripper_roll"],
)
EXPECTED_NAMES = [
    "Home", "Hover-pick", "Descend", "Close", "Lift",
    "Hover-drop", "Descend", "Open", "Lift", "Home",
]


def solve_ik(
    x, y, z,
    *,
    joint2_up=True,
    joint3="auto",
    opening=0.0,
    gripper_roll=0.0,
):
    """Real limit-aware IK; the implementation lives in robot_arm.py."""
    return ra.solve_ik_limited(
        x, y, z, config=CONFIG, joint2_up=joint2_up, joint3=joint3,
        opening=opening, gripper_roll=gripper_roll,
    )


def fake_ik(_x, _y, _z, **_kwargs):
    return HOME


def fk(angles, opening):
    return ra.forward_kinematics(
        angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
        config=CONFIG, opening=opening, gripper_roll=angles.joint4,
    )
