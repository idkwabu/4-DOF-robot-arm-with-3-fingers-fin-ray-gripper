"""Stream robot_state.json poses to an ESP32 motor controller.

The PC-to-ESP32 link stays a newline-terminated CSV line, but the values are
now engineering units rather than generic hobby-servo percentages:

    base, joint1, joint2, joint3, gripper_roll, gripper

The five AK V3 actuators receive degrees over CubeMars CAN.  The MG996R
gripper receives a calibrated 0..180 degree PWM target derived from the
normalized 0..1 closure stored in robot_state.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.robot_contract import JOINT_LIMITS, normalize_gripper_value


@dataclass(frozen=True)
class MotorChannel:
    """One actuator on the ESP32, with its logical key and hardware identity."""

    key: str
    actuator: str
    bus: str
    address: int


# CAN IDs are standard 11-bit IDs at 1 Mbit/s.  These are defaults; change them
# in MotorConfig.h if the physical actuators are configured differently.
MOTOR_CHANNELS: tuple[MotorChannel, ...] = (
    MotorChannel("base", "AK45-36 V3", "can", 1),
    MotorChannel("joint1", "AK60-39 V3", "can", 2),
    MotorChannel("joint2", "AK45-36 V3", "can", 3),
    MotorChannel("joint3", "AK45-10 V3", "can", 4),
    MotorChannel("gripper_roll", "AK-10 V3", "can", 5),
    MotorChannel("gripper", "MG996R", "pwm", 13),
)

JOINTS = tuple(channel.key for channel in MOTOR_CHANNELS)
JOINT_RANGES = dict(JOINT_LIMITS)

GRIPPER_MIN_DEG = 0.0  # fully open
GRIPPER_MAX_DEG = 180.0  # fully closed
WIRE_DECIMALS = 3
DEFAULT_STATE_FILE = Path(__file__).resolve().parent / "robot_state.json"


def gripper_closure_to_degrees(closure: float) -> float:
    """Map normalized closure 0..1 to MG996R degrees 0..180."""
    return GRIPPER_MIN_DEG + closure * (GRIPPER_MAX_DEG - GRIPPER_MIN_DEG)


def load_motor_commands(path: Path) -> tuple[float, ...]:
    """Read and validate a pose, returning the six values sent to the ESP32.

    The five arm joints are passed through in degrees.  The gripper is mapped
    from normalized closure to MG996R degrees.  Legacy ``joint4`` and 0..100
    opening percentages are still accepted, as in the previous bridge.
    """
    with path.open(encoding="utf-8") as state_file:
        state: Any = json.load(state_file)

    if not isinstance(state, dict):
        raise ValueError(f"{path} must contain a JSON object.")

    commands: list[float] = []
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
            commands.append(round(gripper_closure_to_degrees(normalized), WIRE_DECIMALS))
            continue

        minimum, maximum = JOINT_RANGES[joint]
        if not minimum <= value <= maximum:
            raise ValueError(
                f"{path}: {joint}={value} is outside {minimum}..{maximum}."
            )
        commands.append(round(float(value), WIRE_DECIMALS))
    return tuple(commands)


def format_commands(commands: tuple[float, ...]) -> str:
    """Render commands as the CSV line expected by motor_control.ino."""
    return ",".join(f"{value:g}" for value in commands)


def parse_echo(response: str) -> tuple[float, ...] | None:
    """Return echoed/measured values from ``OK,<csv>`` or None for plain OK."""
    if response == "OK":
        return None
    if not response.startswith("OK,"):
        raise RuntimeError(f"ESP32 rejected pose (response: {response!r}).")
    fields = response[3:].split(",")
    if len(fields) != len(JOINTS):
        raise RuntimeError(f"ESP32 echoed {len(fields)} values, expected {len(JOINTS)}.")
    try:
        return tuple(float(field) for field in fields)
    except ValueError as error:
        raise RuntimeError(f"ESP32 echoed a non-numeric value: {response!r}.") from error


def read_response(connection: Any) -> tuple[str, str | None]:
    """Read one acknowledged line, skipping asynchronous FB/fault/WD lines."""
    feedback: str | None = None
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        line = connection.readline().decode("ascii", errors="replace").strip()
        if not line:
            continue
        if line.startswith(("FB,", "WD:", "READY", "ERR:actuator")):
            feedback = line
            continue
        return line, feedback
    raise RuntimeError("ESP32 did not acknowledge the command within 1 s.")


def verify_echo(sent: tuple[float, ...], echoed: tuple[float, ...] | None) -> None:
    """Compare the ESP32 report with the commanded pose within wire precision."""
    if echoed is None:
        return
    for key, expected, actual in zip(JOINTS, sent, echoed):
        if not math.isclose(expected, actual, rel_tol=1e-5, abs_tol=0.05):
            raise RuntimeError(
                f"ESP32 reported {key}={actual}, expected {expected}."
            )


def state_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.size


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Watch robot_state.json and send six motor commands over serial."
    )
    parser.add_argument("--port", required=True, help="ESP32 serial port (for example COM3)")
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

    channels = ", ".join(
        f"{channel.key}={channel.actuator} ({channel.bus} {channel.address})"
        for channel in MOTOR_CHANNELS
    )
    print(f"Motor map: {channels}")

    try:
        with serial.Serial(args.port, args.baud, timeout=1, write_timeout=1) as connection:
            # Opening the port resets most ESP32 boards.
            time.sleep(2)
            last_signature = None
            print(f"Watching {args.state} on {args.port} at {args.baud} baud.")
            while True:
                signature = state_signature(args.state)
                if signature != last_signature:
                    commands = load_motor_commands(args.state)
                    line = format_commands(commands)
                    connection.write((line + "\n").encode("ascii"))
                    connection.flush()
                    response, feedback = read_response(connection)
                    verify_echo(commands, parse_echo(response))
                    last_signature = signature
                    print(f"Sent motor commands: {line}")
                    if response != "OK":
                        print(f"ESP32 report: {response}")
                    if feedback:
                        print(f"ESP32 feedback: {feedback}")
                time.sleep(args.poll)
    except KeyboardInterrupt:
        print("\nStopped.")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Motor controller error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
