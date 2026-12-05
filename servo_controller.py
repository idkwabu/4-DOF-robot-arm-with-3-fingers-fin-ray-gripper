"""Stream robot_state.json poses to a six-servo Arduino controller."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from core.robot_contract import JOINT_LIMITS, normalize_gripper_value


JOINT_RANGES = dict(JOINT_LIMITS)
JOINTS = ("base", "joint1", "joint2", "joint3", "gripper_roll", "gripper")
DEFAULT_STATE_FILE = Path(__file__).resolve().parent / "robot_state.json"


def load_servo_positions(path: Path) -> tuple[int, ...]:
    """Read and validate the pose, mapping each joint's full range to 0..180.

    The gripper value is normalized closure: 0 (open) -> 0, 1 (closed) -> 180.
    """
    with path.open(encoding="utf-8") as state_file:
        state: Any = json.load(state_file)

    if not isinstance(state, dict):
        raise ValueError(f"{path} must contain a JSON object.")

    positions = []
    for joint in JOINTS:
        if joint == "gripper_roll" and joint not in state and "joint4" in state:
            value = state["joint4"]
        else:
            value = state.get(joint, 0 if joint == "gripper_roll" else None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path}: {joint} must be a number.")
        if joint == "gripper":
            normalized = normalize_gripper_value(value)
            if normalized is None:
                raise ValueError(f"{path}: gripper={value} is outside 0..1.")
            value = normalized
        minimum, maximum = JOINT_RANGES[joint]
        if not minimum <= value <= maximum:
            raise ValueError(
                f"{path}: {joint}={value} is outside {minimum}..{maximum}."
            )
        positions.append(round((value - minimum) * 180 / (maximum - minimum)))
    return tuple(positions)


def state_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Watch robot_state.json and send six servo positions over serial."
    )
    parser.add_argument("--port", required=True, help="Arduino serial port (for example COM3)")
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE_FILE)
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--poll", type=float, default=0.1, help="File polling interval in seconds")
    args = parser.parse_args()
    if args.poll <= 0:
        parser.error("--poll must be greater than zero")

    try:
        import serial
    except ImportError:
        print("pyserial is required; install it with: pip install pyserial", file=sys.stderr)
        return 1

    try:
        with serial.Serial(args.port, args.baud, timeout=1, write_timeout=1) as connection:
            # Opening a serial port resets most Arduino boards.
            time.sleep(2)
            last_signature = None
            print(f"Watching {args.state} on {args.port} at {args.baud} baud.")
            while True:
                signature = state_signature(args.state)
                if signature != last_signature:
                    positions = load_servo_positions(args.state)
                    connection.write((",".join(map(str, positions)) + "\n").encode("ascii"))
                    connection.flush()
                    response = connection.readline().decode("ascii", errors="replace").strip()
                    if response == "OK":
                        echo = None
                    elif response.startswith("OK,"):
                        echo = response[3:]
                        expected = ",".join(map(str, positions))
                        if echo != expected:
                            raise RuntimeError(
                                f"Arduino echoed {echo!r}, expected {expected!r}."
                            )
                    else:
                        raise RuntimeError(f"Arduino rejected pose (response: {response!r}).")
                    last_signature = signature
                    print(f"Sent servo positions: {', '.join(map(str, positions))}")
                    if echo is not None:
                        print(f"Arduino echo: {echo}")
                time.sleep(args.poll)
    except KeyboardInterrupt:
        print("\nStopped.")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Servo controller error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

