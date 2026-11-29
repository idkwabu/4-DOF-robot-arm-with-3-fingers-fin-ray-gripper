"""Continuous keyboard jog control for DUM-E.

One keyboard drives the six values stored in ``robot_state.json``.  Holding a
key jogs one joint; arrow keys, Shift, and V cover the wrist and gripper.
The controller reads the current pose at startup, so control never snaps to a
preset, and writes smoothed poses at 20 Hz for ``servo_controller.py``.

This is Windows-first and uses ``GetAsyncKeyState`` through ``ctypes`` so that
Shift and the arrow keys can be detected without a third-party dependency.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robot_contract import (  # noqa: E402
    JOINT_LIMITS,
    normalize_gripper_value,
    replace_with_retry,
)

ROOT_STATE_FILE = REPO_ROOT / "robot_state.json"
MIND_STATE_FILE = REPO_ROOT / "mind" / "robot_state.json"

JOINTS = (
    "base",
    "joint1",
    "joint2",
    "joint3",
    "gripper_roll",
    "gripper",
)
JOINT_RANGES: Dict[str, tuple[float, float]] = {
    joint: JOINT_LIMITS[joint] for joint in JOINTS
}
DEFAULT_STATE: Dict[str, float] = {
    "base": 90.0,
    "joint1": 90.0,
    "joint2": -60.0,
    "joint3": -60.0,
    "gripper_roll": 0.0,
    "gripper": 0.5,
}

# Win32 virtual-key codes.  Shift and Control cover both left and right where
# the generic code is enough; left/right Shift are checked explicitly too.
VK_CODES: Dict[str, int] = {
    "A": 0x41,
    "D": 0x44,
    "W": 0x57,
    "S": 0x53,
    "Q": 0x51,
    "E": 0x45,
    "R": 0x52,
    "H": 0x48,
    "P": 0x50,
    "UP": 0x26,
    "DOWN": 0x28,
    "LEFT": 0x25,
    "RIGHT": 0x27,
    "LSHIFT": 0xA0,
    "RSHIFT": 0xA1,
    "SPACE": 0x20,
    "ESC": 0x1B,
    "CTRL": 0x11,
    "C": 0x43,
    "V": 0x56,
}

# key -> (joint, direction).  Opposing keys cancel, so A+D means no motion.
JOG_KEYS: Dict[str, tuple[str, float]] = {
    "A": ("base", -1.0),
    "D": ("base", 1.0),
    "W": ("joint1", 1.0),
    "S": ("joint1", -1.0),
    "Q": ("joint2", 1.0),
    "E": ("joint2", -1.0),
    "UP": ("joint3", 1.0),
    "DOWN": ("joint3", -1.0),
    "LEFT": ("gripper_roll", -1.0),
    "RIGHT": ("gripper_roll", 1.0),
    "LSHIFT": ("gripper", -1.0),
    "RSHIFT": ("gripper", -1.0),
    "V": ("gripper", 1.0),
}

# Tk keysym names are lower-case in ``event.keysym``.  These helpers live here
# (rather than in a Tk window) so every host GUI can share the same key map.
KEY_ALIASES: Dict[str, str] = {
    "up": "UP",
    "down": "DOWN",
    "left": "LEFT",
    "right": "RIGHT",
    "shift": "LSHIFT",
    "shift_l": "LSHIFT",
    "shift_r": "RSHIFT",
    "space": "SPACE",
    "escape": "ESC",
    "control": "CTRL",
    "control_l": "CTRL",
    "control_r": "CTRL",
}

SCROLL_KEYS = frozenset({"UP", "DOWN", "LEFT", "RIGHT", "SPACE"})


def normalize_keysym(keysym: str) -> Optional[str]:
    """Convert a Tk ``keysym`` into a keyboard-control key name."""
    if not keysym:
        return None
    symbol = keysym.lower()
    if symbol in KEY_ALIASES:
        return KEY_ALIASES[symbol]
    if len(symbol) == 1 and symbol.isalpha():
        upper = symbol.upper()
        return upper if upper in VK_CODES else None
    return None


class KeyReader:
    """Interface for a source of currently-held keys."""

    def pressed(self) -> FrozenSet[str]:
        raise NotImplementedError


class HeldKeyReader(KeyReader):
    """Expose a mutable set of focused-Tk-held keys to the controller."""

    def __init__(self, held: set[str]) -> None:
        self.held = held

    def pressed(self) -> FrozenSet[str]:
        return frozenset(self.held)


class Win32KeyReader(KeyReader):
    """Read held keys with ``GetAsyncKeyState`` (Windows-only, stdlib-only)."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Keyboard control currently requires Windows.")
        self._get_state = ctypes.windll.user32.GetAsyncKeyState
        self._get_state.argtypes = [ctypes.c_int]
        self._get_state.restype = ctypes.c_short

    def pressed(self) -> FrozenSet[str]:
        held = set()
        for name, code in VK_CODES.items():
            if self._get_state(code) & 0x8000:
                held.add(name)
        return frozenset(held)


@dataclass
class Settings:
    state: Path = ROOT_STATE_FILE
    mirror: Optional[Path] = MIND_STATE_FILE
    poll: float = 0.05
    speed: float = 45.0
    roll_speed: float = 90.0
    grip_speed: float = 0.8
    dry_run: bool = False


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def load_state(path: Path = ROOT_STATE_FILE) -> Dict[str, float]:
    """Load valid joints from ``path``, then the mind copy, then defaults."""
    state = DEFAULT_STATE.copy()
    candidates = [path] if path != ROOT_STATE_FILE else [ROOT_STATE_FILE, MIND_STATE_FILE]
    for candidate in candidates:
        try:
            stored = json.loads(candidate.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            continue
        if not isinstance(stored, dict):
            continue
        for joint in JOINTS:
            value = stored.get(joint)
            if joint == "gripper":
                value = normalize_gripper_value(value)
            low, high = JOINT_RANGES[joint]
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and low <= value <= high
            ):
                state[joint] = float(value)
    return state


def _json_number(value: float) -> float:
    """Round noise away while keeping the state file human-readable."""
    return round(float(value), 6)


def write_state_files(
    state: Dict[str, float], primary: Path, mirror: Optional[Path]
) -> None:
    """Write the pose to the primary file and optional mirror."""
    payload = {joint: _json_number(state[joint]) for joint in JOINTS}
    for path in (primary, mirror):
        if path is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(
            f"{path.name}.tmp.{Path(__file__).name}.{time.perf_counter_ns()}"
        )
        try:
            with temp.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
            replace_with_retry(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def pose_changed(a: Dict[str, float], b: Dict[str, float], tolerance: float = 1e-4) -> bool:
    return any(abs(a[joint] - b[joint]) > tolerance for joint in JOINTS)


class KeyboardController:
    """Turn held keys into gradual, clamped joint motion."""

    def __init__(self, settings: Settings, reader: KeyReader, printer=print) -> None:
        self.settings = settings
        self.reader = reader
        self.printer = printer
        self.startup_pose = load_state(settings.state)
        self.pose = dict(self.startup_pose)
        self.home_target: Optional[Dict[str, float]] = None
        self.last_written: Optional[Dict[str, float]] = None
        self._previous_pressed: FrozenSet[str] = frozenset()

    def clear_edges(self) -> None:
        """Forget held-key edges so a paused controller resumes cleanly."""
        self._previous_pressed = frozenset()

    @staticmethod
    def directions(pressed: FrozenSet[str]) -> Dict[str, float]:
        values = {joint: 0.0 for joint in JOINTS}
        for key in pressed:
            if key in JOG_KEYS:
                joint, direction = JOG_KEYS[key]
                values[joint] += direction
        return {
            joint: clamp(value, -1.0, 1.0)
            for joint, value in values.items()
        }

    def _speed(self, joint: str) -> float:
        if joint == "gripper":
            return self.settings.grip_speed
        if joint == "gripper_roll":
            return self.settings.roll_speed
        return self.settings.speed

    @staticmethod
    def _step_toward(current: float, target: float, limit: float) -> float:
        delta = target - current
        if abs(delta) <= limit:
            return target
        return current + math.copysign(limit, delta)

    def _advance(self, pressed: FrozenSet[str], dt: float) -> None:
        directions = self.directions(pressed)
        if any(directions.values()):
            self.home_target = None

        for joint in JOINTS:
            step = self._speed(joint) * dt
            if self.home_target is None:
                desired = self.pose[joint] + directions[joint] * step
            else:
                desired = self._step_toward(
                    self.pose[joint], self.home_target[joint], step
                )
            low, high = JOINT_RANGES[joint]
            self.pose[joint] = clamp(desired, low, high)

        if self.home_target is not None and all(
            abs(self.pose[joint] - self.home_target[joint]) <= 1e-6
            for joint in JOINTS
        ):
            self.pose = dict(self.home_target)
            self.home_target = None

    def reset(self) -> None:
        """Immediately restore the pose captured at startup."""
        self.pose = dict(self.startup_pose)
        self.home_target = None

    def go_home(self) -> None:
        """Start a smooth move to the default pose; ``_advance`` performs it."""
        self.home_target = dict(DEFAULT_STATE)

    def print_pose(self) -> None:
        """Write one readable line with the current pose."""
        self.printer("pose: " + json.dumps(
            {joint: _json_number(self.pose[joint]) for joint in JOINTS},
            separators=(",", ":"),
        ))

    def tick(self, dt: float, pressed: Optional[FrozenSet[str]] = None) -> bool:
        """Advance one tick.  Return ``False`` when stop keys are pressed."""
        keys = frozenset(self.reader.pressed() if pressed is None else pressed)
        edges = keys - self._previous_pressed
        self._previous_pressed = keys

        if "ESC" in keys or ("CTRL" in keys and "C" in keys):
            return False

        if "R" in edges:
            self.reset()
        if "H" in edges:
            self.go_home()
        if "P" in edges:
            self.print_pose()

        self._advance(keys, dt)
        return True

    def status(self) -> str:
        values = " ".join(f"{joint}={self.pose[joint]:7.2f}" for joint in JOINTS)
        suffix = "  HOME" if self.home_target is not None else ""
        if self.settings.dry_run:
            suffix += "  DRY-RUN"
        return f"\r{values}{suffix}"


KEY_HELP = """\
Controls:
  A / D          base yaw - / +
  W / S          joint1 tilt + / -
  Q / E          joint2 tilt + / -
  Up / Down      joint3 tilt + / -
  Left / Right   gripper roll - / +
  Shift / V      gripper open / close (0 -> 1)
  R              reset to the pose captured at startup
  H              move smoothly to the default/home pose
  P              print the current pose once
  Esc / Ctrl+C   stop and exit
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Control DUM-E with the keyboard via robot_state.json.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=KEY_HELP,
    )
    parser.add_argument("--state", type=Path, default=ROOT_STATE_FILE,
                        help="primary state file (default: root robot_state.json)")
    parser.add_argument("--no-mirror", action="store_true",
                        help="do not also write mind/robot_state.json")
    parser.add_argument("--poll", type=float, default=0.05,
                        help="control tick in seconds (default: 0.05)")
    parser.add_argument("--speed", type=float, default=45.0,
                        help="degrees per second for joints 1-3 and base (default: 45)")
    parser.add_argument("--roll-speed", type=float, default=90.0,
                        help="degrees per second for gripper roll (default: 90)")
    parser.add_argument("--grip-speed", type=float, default=0.8,
                        help="normalized closure per second (default: 0.8)")
    parser.add_argument("--dry-run", action="store_true",
                        help="show the pose without writing any state file")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.poll <= 0:
        print("--poll must be greater than zero.", file=sys.stderr)
        return 2
    if min(args.speed, args.roll_speed, args.grip_speed) <= 0:
        print("Speeds must be greater than zero.", file=sys.stderr)
        return 2

    mirror = None if args.no_mirror or args.state != ROOT_STATE_FILE else MIND_STATE_FILE
    settings = Settings(
        state=args.state,
        mirror=mirror,
        poll=args.poll,
        speed=args.speed,
        roll_speed=args.roll_speed,
        grip_speed=args.grip_speed,
        dry_run=args.dry_run,
    )

    try:
        reader = Win32KeyReader()
    except (RuntimeError, OSError) as error:
        print(f"Keyboard control error: {error}", file=sys.stderr)
        return 2

    controller = KeyboardController(settings, reader)
    print("Keyboard control ready. Start from the current remembered pose.")
    print(KEY_HELP.rstrip())
    if args.dry_run:
        print("Dry run: no state file will be written.")

    last_tick = time.perf_counter()
    try:
        while True:
            now = time.perf_counter()
            if now - last_tick >= settings.poll:
                dt = min(now - last_tick, 0.25)
                last_tick = now
                if not controller.tick(dt):
                    break
                if (
                    not settings.dry_run
                    and (
                        controller.last_written is None
                        or pose_changed(controller.pose, controller.last_written)
                    )
                ):
                    write_state_files(controller.pose, settings.state, settings.mirror)
                    controller.last_written = dict(controller.pose)
                print(controller.status(), end="", flush=True)
            time.sleep(min(settings.poll / 4.0, 0.005))
    except KeyboardInterrupt:
        pass
    finally:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
