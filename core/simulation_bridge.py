"""Unified GUI->Simulink bridge for Dum-E simulation.

The GUI publishes poses (manual/command/joint/XYZ/keyboard) and pick&place
sequence events to ``simulation_bridge.json``. MATLAB's ``sim_dume.m`` reads it.
``robot_state.json`` remains reserved for the GUI <-> motor controller path.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

from core.robot_contract import JOINT_LIMITS, normalize_gripper_value
from core.state_io import write_json_atomic


PROTOCOL_VERSION = 1
BRIDGE_FILE = Path(__file__).resolve().parents[1] / "simulation_bridge.json"

POSE_EVENT_TYPES = {"pose"}
PICK_PLACE_EVENT_TYPES = {
    "session_ready",
    "sequence_started",
    "waypoint",
    "frame",
    "sequence_completed",
    "sequence_stopped",
}
EVENT_TYPES = POSE_EVENT_TYPES | PICK_PLACE_EVENT_TYPES
POSE_KEYS = ("base", "joint1", "joint2", "joint3", "gripper_roll", "gripper")


def normalize_pose(pose: Mapping[str, Any]) -> dict[str, float]:
    """Return a validated six-key pose in GUI/state units."""
    if not isinstance(pose, Mapping):
        raise ValueError("Bridge pose_deg must be an object.")
    out: dict[str, float] = {}
    for key in POSE_KEYS:
        if key not in pose:
            raise ValueError(f"Bridge pose_deg is missing '{key}'.")
        value = pose[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Bridge pose_deg['{key}'] must be a number.")
        number = float(value)
        if key == "gripper":
            normalized = normalize_gripper_value(number)
            if normalized is None:
                raise ValueError("Bridge gripper must be within 0..1 closure.")
            number = normalized
        else:
            low, high = JOINT_LIMITS[key]
            if not (low <= number <= high):
                raise ValueError(
                    f"Bridge pose_deg['{key}'] must be within {low}..{high}."
                )
        out[key] = number
    return out


def publish_message(
    message: Mapping[str, Any], path: Path = BRIDGE_FILE
) -> dict[str, Any]:
    """Atomically publish a complete simulation bridge message."""
    if not isinstance(message, Mapping):
        raise ValueError("Bridge message must be an object.")
    payload = dict(message)
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Unsupported simulation bridge protocol version.")
    event_type = payload.get("event_type")
    if event_type not in EVENT_TYPES:
        raise ValueError("Bridge message has an unsupported event_type.")
    payload["pose_deg"] = normalize_pose(payload.get("pose_deg", {}))
    payload.setdefault("timestamp_unix", time.time())
    if event_type in PICK_PLACE_EVENT_TYPES:
        if not isinstance(payload.get("sequence_id"), str) or not payload["sequence_id"]:
            raise ValueError("Pick/place bridge event must include a sequence_id.")
        if not isinstance(payload.get("event_id"), int) or payload["event_id"] < 1:
            raise ValueError("Pick/place bridge event_id must be a positive integer.")
        waypoint = payload.get("waypoint")
        if not isinstance(waypoint, Mapping) or not isinstance(waypoint.get("ball_phase"), str):
            raise ValueError("Pick/place bridge event must include waypoint.ball_phase.")
        scene = payload.get("scene")
        if not isinstance(scene, Mapping) or not isinstance(scene.get("ball"), Mapping):
            raise ValueError("Pick/place bridge event must include scene.ball.")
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


def publish_pose(
    pose: Mapping[str, Any],
    *,
    source: str = "gui",
    path: Path = BRIDGE_FILE,
) -> dict[str, Any]:
    """Publish a plain pose update for MATLAB simulation."""
    return publish_message(
        {
            "protocol_version": PROTOCOL_VERSION,
            "event_type": "pose",
            "timestamp_unix": time.time(),
            "source": source,
            "pose_deg": dict(pose),
        },
        path,
    )
