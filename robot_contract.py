"""Shared physical joint ranges used by the brain, GUIs, kinematics, and bridges."""

import math
import os
import time
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

# The gripper is a normalized closure: 0 = fully open, 1 = closed.  Older state
# files used 0..100 opening percentages; :func:`normalize_gripper_value`
# converts them on read.
GRIPPER_RANGE: tuple[float, float] = (0.0, 1.0)

JOINT_LIMITS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "base": (-180.0, 180.0),
        "joint1": (0.0, 180.0),
        "joint2": (-150.0, 150.0),
        "joint3": (-120.0, 120.0),
        "joint4": (-180.0, 180.0),
        # Legacy name for joint4, kept for saved poses and the servo bridge.
        "gripper_roll": (-180.0, 180.0),
        "gripper": GRIPPER_RANGE,
    }
)


def normalize_gripper_value(value: Any) -> float | None:
    """Return a state gripper value as ``0..1`` closure, or ``None`` if unusable.

    Values greater than 1 are treated as legacy opening percentages, so an old
    ``100`` becomes ``0.0`` (fully open).  Values already in ``0..1`` are kept
    unchanged.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    if number > 1.0:
        number = 1.0 - number / 100.0
    if GRIPPER_RANGE[0] <= number <= GRIPPER_RANGE[1]:
        return number
    return None


def replace_with_retry(
    temp: Path, path: Path, attempts: int = 8, delay: float = 0.025
) -> None:
    """Replace ``path`` with ``temp``, tolerating brief Windows file locks.

    Readers such as the MATLAB follower and the servo bridge open
    ``robot_state.json`` repeatedly.  On Windows that can briefly prevent an
    atomic rename.  Rename first; if it stays locked, fall back to writing the
    bytes in place.  A final failure raises with a clear, actionable message.
    """
    last_error: OSError | None = None
    for _ in range(attempts):
        try:
            os.replace(temp, path)
            return
        except PermissionError as error:
            last_error = error
            time.sleep(delay)

    data = temp.read_bytes()
    for _ in range(attempts):
        try:
            with path.open("wb") as handle:
                handle.write(data)
            temp.unlink(missing_ok=True)
            return
        except PermissionError as error:
            last_error = error
            time.sleep(delay)

    raise RuntimeError(
        f"Could not update {path}: the file is locked or inaccessible ({last_error})."
    ) from last_error
