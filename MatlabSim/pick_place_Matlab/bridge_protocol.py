"""Atomic file bridge used only by the local pick-and-place simulation."""

import sys
import time
from pathlib import Path
from typing import Any, Mapping

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parents[1]
# Keep local package resolution first; add repo root as fallback for shared core.
for _p in (BASE_DIR, PROJECT_DIR):
    _sp = str(_p)
    if _sp not in sys.path:
        sys.path.append(_sp)

from core.robot_contract import JOINT_LIMITS, normalize_gripper_value
from core.state_io import write_json_atomic


PROTOCOL_VERSION = 1
BRIDGE_FILE = Path(__file__).resolve().parent / "pick_place_bridge.json"
POSE_KEYS = ("base", "joint1", "joint2", "joint3", "gripper_roll", "gripper")


def normalize_pose(pose: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(pose, Mapping):
        raise ValueError("Bridge pose_deg must be an object.")
    out: dict[str, float] = {}
    for key in POSE_KEYS:
        if key not in pose:
            raise ValueError(f"Bridge pose_deg is missing '{key}'.")
        value = float(pose[key])
        if key == "gripper":
            out[key] = normalize_gripper_value(value)
            continue
        lo, hi = JOINT_LIMITS[key]
        if value < lo or value > hi:
            raise ValueError(f"Bridge pose_deg['{key}'] is out of range.")
        out[key] = round(value, 6)
    return out


def publish_message(
    message: Mapping[str, Any], path: Path = BRIDGE_FILE
) -> dict[str, Any]:
    """Atomically publish a complete GUI event to the MATLAB bridge file."""
    if message.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Unsupported pick/place bridge protocol version.")
    if not isinstance(message.get("sequence_id"), str):
        raise ValueError("Bridge event must include a sequence_id.")
    if not isinstance(message.get("event_id"), int) or message["event_id"] < 1:
        raise ValueError("Bridge event_id must be a positive integer.")
    if not isinstance(message.get("event_type"), str):
        raise ValueError("Bridge event must include an event_type.")
    payload = dict(message)
    if "pose_deg" in payload:
        payload["pose_deg"] = normalize_pose(payload["pose_deg"])
    write_json_atomic(
        Path(path),
        payload,
        temp_suffix=".tmp",
        make_parents=True,
        unique=True,
        cleanup=True,
        flush=False,
    )
    return payload


_pose_event_id = 0
_pose_sequence_id = "pose-stream"


def publish_pose(
    pose: Mapping[str, Any],
    *,
    source: str = "gui",
    path: Path = BRIDGE_FILE,
    sequence_id: str | None = None,
    scene: Mapping[str, Any] | None = None,
    ball_phase: str = "at_pick",
    waypoint_name: str = "Live",
) -> dict[str, Any]:
    global _pose_event_id
    _pose_event_id += 1
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "sequence_id": sequence_id or _pose_sequence_id,
        "event_id": _pose_event_id,
        "event_type": "pose",
        "source": source,
        "timestamp_unix": time.time(),
        "pose_deg": normalize_pose(pose),
        "waypoint": {
            "index": 0,
            "name": waypoint_name,
            "ball_phase": ball_phase,
        },
        "scene": dict(scene) if isinstance(scene, Mapping) else {
            "coordinate_frame": "gui_world_xyz_up",
            "units": "mm",
            "ball": {
                "radius_mm": 30.0,
                "spawn_center_mm": [200.0, 0.0, 30.0],
                "center_mm": [200.0, 0.0, 30.0],
                "phase": ball_phase,
            },
            "destination": {
                "ball_center_mm": [200.0, 0.0, 30.0],
                "zone_center_xy_mm": [200.0, 0.0],
                "surface_z_mm": 0.0,
                "size_mm": [120.0, 120.0],
                "rim_height_mm": 10.0,
            },
        },
    }
    return publish_message(payload, path=path)
