"""Atomic JSON persistence shared by the robot state writers.

The GUI apps, keyboard controller and vision controller all write the same
``robot_state.json`` shape.  They used to repeat the temp-file/replace dance;
this module owns it while each caller keeps its own file paths and policy.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from core.robot_contract import replace_with_retry


def write_json_atomic(
    path: Path,
    data: Any,
    *,
    temp_suffix: str = ".tmp",
    make_parents: bool = False,
    unique: bool = False,
    cleanup: bool = False,
    flush: bool = True,
) -> None:
    """Write JSON through a sibling temp file, then replace the target.

    ``unique`` adds a nanosecond stamp for writers that may race; ``cleanup``
    removes the temp file if the replace fails.  ``make_parents`` creates the
    destination directory first.  The default matches the legacy fixed
    ``robot_state.json.tmp`` behaviour.
    """
    if make_parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(
        f"{path.name}{temp_suffix}.{time.perf_counter_ns()}" if unique
        else f"{path.name}{temp_suffix}"
    )
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
            if flush:
                handle.flush()
        replace_with_retry(temp, path)
    finally:
        if cleanup:
            temp.unlink(missing_ok=True)


def write_pose_files(
    state: Mapping[str, float],
    joints: Iterable[str],
    primary: Path,
    mirror: Optional[Path] = None,
    *,
    temp_suffix: str,
) -> None:
    """Write a rounded six-key pose to the primary file and optional mirror."""
    payload = {joint: round(float(state[joint]), 6) for joint in joints}
    for path in (primary, mirror):
        if path is None:
            continue
        write_json_atomic(
            path, payload, temp_suffix=temp_suffix, make_parents=True,
            unique=True, cleanup=True, flush=False,
        )


class PoseRateLimiter:
    """Throttle repeated live-pose writes to a fixed interval."""

    def __init__(self, min_interval_s: float = 0.05) -> None:
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._next_at = 0.0

    def should_write(self, now: float | None = None) -> bool:
        timestamp = time.perf_counter() if now is None else float(now)
        if timestamp < self._next_at:
            return False
        self._next_at = timestamp + self.min_interval_s
        return True

    def reset(self) -> None:
        self._next_at = 0.0

