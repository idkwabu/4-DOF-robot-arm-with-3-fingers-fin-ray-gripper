"""Atomic file bridge used only by the local pick-and-place simulation."""

from pathlib import Path
from typing import Any, Mapping

from core.state_io import write_json_atomic


PROTOCOL_VERSION = 1
BRIDGE_FILE = Path(__file__).resolve().parent / "pick_place_bridge.json"


def publish_message(
    message: Mapping[str, Any], path: Path = BRIDGE_FILE
) -> None:
    """Atomically publish a complete GUI event to the MATLAB bridge file."""
    if message.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Unsupported pick/place bridge protocol version.")
    if not isinstance(message.get("sequence_id"), str):
        raise ValueError("Bridge event must include a sequence_id.")
    if not isinstance(message.get("event_id"), int) or message["event_id"] < 1:
        raise ValueError("Bridge event_id must be a positive integer.")
    if not isinstance(message.get("event_type"), str):
        raise ValueError("Bridge event must include an event_type.")
    write_json_atomic(
        Path(path),
        dict(message),
        temp_suffix=".tmp",
        make_parents=True,
        unique=True,
        cleanup=True,
        flush=False,
    )
