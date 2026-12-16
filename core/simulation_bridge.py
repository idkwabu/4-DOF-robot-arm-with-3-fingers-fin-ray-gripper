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
    "sequence_completed",
    "sequence_stopped",
}
EVENT_TYPES = POSE_EVENT_TYPES | PICK_PLACE_EVENT_TYPES
POSE_KEYS = ("base", "joint1", "joint2", "joint3", "gripper_roll", "gripper")
POSE_EPS = 1e-4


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


def poses_close(left: Mapping[str, Any], right: Mapping[str, Any], eps: float = POSE_EPS) -> bool:
    """Return True when two normalized pose mappings are effectively identical."""
    try:
        a = normalize_pose(left)
        b = normalize_pose(right)
    except Exception:
        return False
    return all(abs(a[key] - b[key]) <= eps for key in POSE_KEYS)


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
    elif event_type == "pose":
        # Continuous pose samples may optionally carry pick/place context so
        # Simscape can keep ball attach/scene state while following motion.
        if "waypoint" in payload:
            waypoint = payload.get("waypoint")
            if not isinstance(waypoint, Mapping) or not isinstance(waypoint.get("ball_phase"), str):
                raise ValueError("Pose bridge waypoint.ball_phase must be a string when present.")
        if "scene" in payload:
            scene = payload.get("scene")
            if not isinstance(scene, Mapping) or not isinstance(scene.get("ball"), Mapping):
                raise ValueError("Pose bridge scene.ball must be present when scene is included.")
        if "event_id" in payload and (not isinstance(payload["event_id"], int) or payload["event_id"] < 1):
            raise ValueError("Pose bridge event_id must be a positive integer when present.")
        if "sequence_id" in payload and (not isinstance(payload["sequence_id"], str) or not payload["sequence_id"]):
            raise ValueError("Pose bridge sequence_id must be a non-empty string when present.")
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
    sequence_id: str | None = None,
    event_id: int | None = None,
    waypoint: Mapping[str, Any] | None = None,
    scene: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Publish a pose update for MATLAB simulation.

    Optional sequence/waypoint/scene fields allow continuous streaming during
    pick-and-place motion while preserving ball attach semantics.
    """
    payload: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "event_type": "pose",
        "timestamp_unix": time.time(),
        "source": source,
        "pose_deg": dict(pose),
    }
    if sequence_id is not None:
        payload["sequence_id"] = sequence_id
    if event_id is not None:
        payload["event_id"] = event_id
    if waypoint is not None:
        payload["waypoint"] = dict(waypoint)
    if scene is not None:
        payload["scene"] = dict(scene)
    if extra:
        payload.update(dict(extra))
    return publish_message(payload, path)
