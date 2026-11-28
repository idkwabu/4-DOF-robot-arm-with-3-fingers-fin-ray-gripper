"""Shared physical joint ranges used by the brain, GUIs, kinematics, and bridges."""

import math
from types import MappingProxyType
from typing import Any, Mapping

# The gripper is a normalized opening: 0 = closed, 1 = fully open.  Older state
# files used 0..100; :func:`normalize_gripper_value` converts them on read.
GRIPPER_RANGE: tuple[float, float] = (0.0, 1.0)

JOINT_LIMITS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "base": (-180.0, 180.0),
        "joint1": (-90.0, 90.0),
        "joint2": (-150.0, 150.0),
        "joint3": (-120.0, 120.0),
        "joint4": (-180.0, 180.0),
        # Legacy name for joint4, kept for saved poses and the servo bridge.
        "gripper_roll": (-180.0, 180.0),
        "gripper": GRIPPER_RANGE,
    }
)


def normalize_gripper_value(value: Any) -> float | None:
    """Return a state gripper value as ``0..1``, or ``None`` if unusable.

    Values greater than 1 are treated as legacy opening percentages, so an old
    ``100`` becomes ``1.0``.  Values already in ``0..1`` are kept unchanged.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    if number > 1.0:
        number /= 100.0
    if GRIPPER_RANGE[0] <= number <= GRIPPER_RANGE[1]:
        return number
    return None
