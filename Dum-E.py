"""
DUM-E - the desktop host for the shared DUM-E libraries.

The heavy lifting lives in tested modules:

    mind/mind.py                 command parsing, state files, local model
    movements/robot_arm.py       kinematics, animation and the 3D renderer
    keyboard_control/            continuous keyboard jogging
    view_limits.py               origin-centred zoom/grid view boxes
    gui_widgets.py               small Tk entry/output widgets

This file composes those modules into one Tkinter window: a Command tab, pose
and XYZ inputs, Keyboard jogging, a ball Pick & place mode, and a single shared
3D canvas.  It keeps thin adapters for the original single-file API so existing
launchers and tests keep working.

Everything shares ONE angle contract, the one the trained model was fitted
against and that ``robot_state.json`` already stores:

    base  -180 .. 180   yaw about +Z, 0 = +X, 90 = +Y, +/-180 = -X
    joint1   0 .. 180   shoulder angle: 0/180 horizontal, 90 straight up
    joint2 -150 .. 150   link L2 RELATIVE to L1
    joint3 -120 .. 120   link L3 RELATIVE to L2
    joint4 -180 .. 180   wrist/tool roll about the tool axis (legacy gripper_roll)
    gripper   0 .. 1     0 = fully open, 1 = closed (normalized closure)

Run it with:

    python Dum-E.py

Run the symmetrical two-finger version with:

    python Dum-E-2finger.py

It shares ``mind/robot_command.json`` and ``mind/robot_state.json`` with
``mind/mind.py``, so the CLI and this window drive the same arm and remember the
same pose.
"""
from __future__ import annotations

import json
import math
import queue
import sys
import threading
import time
import tkinter as tk
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Optional, cast

from robot_contract import JOINT_LIMITS
from view_limits import (
    Limits,
    ZOOM_IN_FACTOR,
    ZOOM_OUT_FACTOR,
    origin_centered_limits,
    span,
    zoom_limits,
    zoom_within_bounds,
)

BASE_DIR = Path(__file__).resolve().parent
MIND_DIR = BASE_DIR / "mind"
MOVEMENTS_DIR = BASE_DIR / "movements"
KEYBOARD_DIR = BASE_DIR / "keyboard_control"
for _directory in (BASE_DIR, MIND_DIR, MOVEMENTS_DIR, KEYBOARD_DIR):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import mind as brain  # noqa: E402
import robot_arm as ra  # noqa: E402
import keyboard_control as kc  # noqa: E402
from pick_place_demo import pick_place_gui as pick_gui  # noqa: E402
from gui_widgets import (  # noqa: E402
    JOINT_ENTRY_WIDTH,
    JOINT_LABEL_WIDTH,
    UI_FONT,
    UI_PAD_X,
    UI_PAD_Y,
    VALUE_FONT,
    _Field,
    _SpinField,
    _opt_opening,
    _req_float,
    _same_pose,
)

ALL_JOINTS = brain.ALL_JOINTS
DEFAULT_STATE = brain.DEFAULT_STATE
HELP_TEXT = brain.HELP_TEXT
JOINT_RANGES = brain.JOINT_RANGES
MOVE_ACTIONS = brain.MOVE_ACTIONS
SYSTEM_PROMPT = brain.SYSTEM_PROMPT
MODEL_PATH = brain.MODEL_PATH
PROMPT_FILE = brain.PROMPT_FILE
build_local_command = brain.build_local_command
coerce_action = brain.coerce_action
is_valid_command = brain.is_valid_command
local_overrides = brain.local_overrides
parse_intent = brain.parse_intent
resolve_command = brain.resolve_command
_in_range = brain._in_range
_number = brain._number

# Shared with mind/mind.py and the previous GUI, so whichever program the
# hardware is watching, both brains write the same command and the same pose.
COMMAND_FILE = MIND_DIR / "robot_command.json"
STATE_FILE = MIND_DIR / "robot_state.json"
ROOT_STATE_FILE = BASE_DIR / "robot_state.json"

# JointAngles field name -> the key it has in JOINT_RANGES.  Only the base yaw
# is spelled differently, because the dataclass inherited the old name.
ANGLE_JOINTS = (("theta_base", "base"), ("joint1", "joint1"),
                ("joint2", "joint2"), ("joint3", "joint3"),
                ("joint4", "joint4"))

# The side panel shows each physical control once: joint4 replaces the legacy
# gripper_roll row, and gripper is the normalized closure (0 = open, 1 = closed).
POSE_KEYS = ("base", "joint1", "joint2", "joint3", "joint4", "gripper")
POSE_LABELS = {
    "base": "Base", "joint1": "J1", "joint2": "J2", "joint3": "J3",
    "joint4": "J4", "gripper": "Grip",
}

PANEL_TOP_PAD = 12
JOINT_TOP_PAD = 8

# How often the Command tab drains finished model requests off the worker thread.
POLL_INTERVAL_MS = 60
MODEL_REQUEST_QUEUE_SIZE = 1
# =====================================================================
# 1. REMEMBERED POSE, COMMANDS AND THE LOCAL MODEL
# =====================================================================

def _write_json(path: Path, data: dict) -> None:
    """Write via a sibling temp file, then retry the Windows-safe replace."""
    brain._write_json(path, data)


def load_state() -> dict:
    """The last pose Dum-E remembers, per joint."""
    return brain.load_state(STATE_FILE)


def ensure_state_file() -> dict:
    """Guarantee both state files exist, creating the default pose if needed."""
    state = brain.ensure_state_file(STATE_FILE)
    _write_json(ROOT_STATE_FILE, state)
    return state


def save_state(command: dict) -> None:
    """Fold a command into the remembered pose and mirror it at the root."""
    action = command["action"]
    if action not in MOVE_ACTIONS and action != "home":
        return
    brain.save_state(command, STATE_FILE)
    _write_json(ROOT_STATE_FILE, brain.load_state(STATE_FILE))


def save_pose_state(pose: dict) -> None:
    """Persist a complete, validated pose produced by a GUI visualization mode."""
    state = brain.save_pose_state(pose, STATE_FILE)
    _write_json(ROOT_STATE_FILE, state)


def absolute_command(command: dict) -> dict:
    """The command with every unspecified angle filled in from memory."""
    return brain.absolute_command(command, STATE_FILE)


def save_command(command: dict) -> None:
    # Writing the absolute form here means no caller can put a null on disk.
    brain.save_command(command, COMMAND_FILE, STATE_FILE)


# The model prompt, parsing and validation all live in mind/mind.py.  These two
# names stay here because the GUI worker thread and older scripts import them.
_load_model = brain._load_model
ask_model = brain._ask_model


# =====================================================================
# 2. GEOMETRY, KINEMATICS AND RENDERING ADAPTERS
# =====================================================================

class RobotConfig(ra.RobotConfig):
    """Shared config with legacy Dum-E keyword names.

    The old single-file app called the finger settings ``finger_count``,
    ``finger_spread`` and ``finger_curl``.  Translating here keeps launchers
    such as ``Dum-E-2finger.py`` unchanged while the library stays canonical.
    """

    def __init__(self, **kwargs: Any) -> None:
        aliases = {
            "finger_count": "gripper_fingers",
            "finger_spread": "finger_opening_deg",
            "finger_curl": "finger_curl_deg",
        }
        translated = {aliases.get(key, key): value for key, value in kwargs.items()}
        translated.setdefault("l0", ra.L0)
        translated.setdefault("l1", ra.L1)
        translated.setdefault("l2", ra.L2)
        translated.setdefault("l3", ra.L3)
        translated.setdefault("wrist_stem_angle", ra.WRIST_STEM_ANGLE)
        translated.setdefault("gripper_fingers", ra.GRIPPER_FINGERS)
        translated.setdefault("finger_length", ra.FINGER_LENGTH)
        translated.setdefault("finger_opening_deg", ra.FINGER_OPENING_DEG)
        translated.setdefault("finger_curl_deg", ra.FINGER_CURL_DEG)
        translated.setdefault("gripper_opening", ra.GRIPPER_OPENING)
        translated.setdefault("joint_limits", dict(ra.JOINT_LIMITS))
        super().__init__(**translated)


JointAngles = ra.JointAngles
CartesianPoint = ra.CartesianPoint
GripperPose = ra.FingerGripper


class RobotView(ra.RobotView):
    """Shared renderer with Dum-E's original ``(angles, opening, target)`` order."""

    def draw(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        angles: JointAngles,
        opening: float | None = None,
        target: CartesianPoint | None = None,
        fixed_limits: Limits | None = None,
        grid_span: float | None = None,
    ) -> list:
        if fixed_limits is None:
            fixed_limits = animation_limits((angles,), opening, target, self.cfg)
        return super().draw(
            angles, target=target, opening=opening, fixed_limits=fixed_limits,
            grid_span=grid_span,
        )

L0 = ra.L0
L1 = ra.L1
L2 = ra.L2
L3 = ra.L3
FINGER_LENGTH = ra.FINGER_LENGTH
FINGER_CURL_DEG = ra.FINGER_CURL_DEG
FINGER_ARC_RADIUS = ra.FINGER_ARC_RADIUS
FINGER_BASE_RADIUS = ra.FINGER_BASE_RADIUS
GRIP_DEPTH = ra.GRIP_DEPTH
FINGER_PATH_SAMPLES = ra.FINGER_PATH_SAMPLES
STEM_DOWN_ANGLE_DEG = ra.STEM_DOWN_ANGLE_DEG
BASE_RADIUS_MM = ra.BASE_RADIUS_MM
VIZ_ANIM_FRAMES = ra.VIZ_ANIM_FRAMES
VIZ_ANIM_FRAME_MS = ra.VIZ_ANIM_FRAME_MS
REACH_EPSILON_MM = ra.REACH_EPSILON_MM
POSITION_TOLERANCE_MM = 0.5

CONFIG = RobotConfig()
HOME_ANGLES = JointAngles(DEFAULT_STATE["base"], DEFAULT_STATE["joint1"],
                          DEFAULT_STATE["joint2"], DEFAULT_STATE["joint3"],
                          DEFAULT_STATE["gripper_roll"])


def check_joint_limits(angles: JointAngles, config: ra.RobotConfig = CONFIG) -> bool:
    return ra.check_joint_limits(
        angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
        config, angles.joint4,
    )


def _require_limits(angles: JointAngles, config: ra.RobotConfig = CONFIG) -> None:
    if not check_joint_limits(angles, config):
        raise ValueError(
            "The solution leaves a joint outside its range: "
            f"base {angles.theta_base:.2f}, joint1 {angles.joint1:.2f}, "
            f"joint2 {angles.joint2:.2f}, joint3 {angles.joint3:.2f}, "
            f"joint4 {angles.joint4:.2f}."
        )


def gripper_spread(opening: float | None, config: ra.RobotConfig = CONFIG) -> float:
    """Radians a finger sits off the tool axis."""
    spread, _, _, _ = ra._gripper_pose_params(config, opening)
    return spread


def forward_kinematics(
    angles: JointAngles, opening: float | None = 0.0,
    config: ra.RobotConfig = CONFIG,
) -> CartesianPoint:
    """World position of the grip point for a pose."""
    _require_limits(angles, config)
    return ra.forward_kinematics(
        angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
        config=config, opening=opening, gripper_roll=angles.joint4,
    )


def gripper_pose(
    angles: JointAngles, opening: float | None = 0.0,
    config: ra.RobotConfig = CONFIG,
) -> GripperPose:
    """Every joint origin, the tool axis and the fingertips for a pose."""
    _require_limits(angles, config)
    pose = ra.gripper_pose(
        angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
        config=config, opening=opening, gripper_roll=angles.joint4,
    )
    # The library reports spread in degrees; the old Dum-E pose reported it in
    # radians.  Keep the old contract for callers written against this file.
    return replace(pose, spread=math.radians(pose.spread))


def inverse_kinematics(
    x: float, y: float, z: float, joint2_up: bool = True,
    joint3: float | str = "auto", opening: float | None = 0.0,
    config: ra.RobotConfig = CONFIG, gripper_roll: float = 0.0,
) -> JointAngles:
    """Solve for the joint angles that put the grip point on (x, y, z)."""
    solve = lambda up: ra.inverse_kinematics(
        x, y, z, joint2_up=up, config=config, opening=opening,
        joint3=joint3, gripper_roll=gripper_roll,
    )
    if isinstance(joint3, str) and joint3.strip().lower() == "down":
        # The constrained wrist mode must also respect the joint limits and
        # retry the other elbow branch, as the original solver did.
        last = ""
        for branch in (joint2_up, not joint2_up):
            try:
                pose = solve(branch)
            except ValueError as exc:
                last = str(exc)
                continue
            if check_joint_limits(pose, config):
                return pose
        raise ValueError(
            f"No straight-down wrist pose reaches ({x:.1f}, {y:.1f}, {z:.1f}) mm "
            "within the joint limits."
            + (f" Last reason: {last}" if last else "")
        )
    pose = solve(joint2_up)
    if not check_joint_limits(pose, config):
        raise ValueError(
            f"No arm pose reaches ({x:.1f}, {y:.1f}, {z:.1f}) mm within the "
            "joint limits."
        )
    return pose


def is_reachable(
    x: float, y: float, z: float, joint3: float | str = "auto",
    opening: float | None = 0.0, config: ra.RobotConfig = CONFIG,
) -> bool:
    """True when a limit-valid grip-point pose exists for the target."""
    if not all(math.isfinite(value) for value in (x, y, z)):
        return False
    try:
        inverse_kinematics(x, y, z, opening=opening, config=config, joint3=joint3)
    except ValueError:
        return False
    return True


def _forearm(joint3: float, opening: float | None, config: ra.RobotConfig = CONFIG):
    """Effective forearm length and direction for a wrist angle in radians."""
    return ra.forearm_for_joint3(joint3, config, opening)


def verify_fk_ik(
    samples: int = 20, opening: float | None = 0.0,
    config: ra.RobotConfig = CONFIG,
) -> str:
    """Round-trip random poses and report the worst error in Dum-E's format."""
    import random

    if samples < 1:
        raise ValueError("samples must be at least 1.")
    gripper_spread(opening, config)
    rng = random.Random(7)
    worst = 0.0
    solved = 0
    for _ in range(samples):
        angles = JointAngles(
            rng.uniform(*JOINT_RANGES["base"]),
            rng.uniform(*JOINT_RANGES["joint1"]),
            rng.uniform(*JOINT_RANGES["joint2"]),
            rng.uniform(*JOINT_RANGES["joint3"]),
        )
        goal = forward_kinematics(angles, opening, config)
        _, delta = _forearm(math.radians(angles.joint3), opening, config)
        joint2_up = math.radians(angles.joint2) + delta <= 0.0
        try:
            back = inverse_kinematics(
                goal.x, goal.y, goal.z, joint2_up=joint2_up,
                opening=opening, config=config,
            )
        except ValueError:
            continue
        solved += 1
        again = forward_kinematics(back, opening, config)
        worst = max(worst, math.dist((goal.x, goal.y, goal.z), (again.x, again.y, again.z)))
    verdict = (
        "PASS"
        if solved == samples and worst <= POSITION_TOLERANCE_MM
        else "FAIL"
    )
    return (
        f"FK -> IK -> FK round trip over {samples} random poses\n"
        f"  solved            : {solved}/{samples}\n"
        f"  worst error       : {worst:.4f} mm (tolerance {POSITION_TOLERANCE_MM} mm)\n"
        f"  verdict           : {verdict}"
    )


interpolate_joints = ra.interpolate_joints
interpolate_opening = ra.interpolate_opening


def animation_limits(
    frames: Iterable[JointAngles],
    opening: float | Sequence[float] | None = 0.0,
    target: CartesianPoint | None = None,
    config: ra.RobotConfig = CONFIG,
) -> Limits:
    """Equal-aspect box enclosing every pose in a trajectory.

    The framing policy is Dum-E's own: it keeps the origin and three synthetic
    reach markers in view.  Only the points being framed come from the shared
    geometry helpers.
    """
    frames = list(frames)
    if opening is None or isinstance(opening, (int, float)):
        openings = [opening] * len(frames)
    else:
        openings = list(opening)
        if len(openings) != len(frames):
            raise ValueError(
                f"opening sequence length {len(openings)} does not match "
                f"frame count {len(frames)}."
            )
    points: list[CartesianPoint] = []
    points.extend(
        CartesianPoint(BASE_RADIUS_MM * math.cos(angle),
                       BASE_RADIUS_MM * math.sin(angle), 0.0)
        for angle in (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
    )
    for angles, op in zip(frames, openings):
        pose = gripper_pose(angles, op, config)
        points.extend([pose.joint1, pose.joint2, pose.joint3, pose.gripper_mount])
        points.extend(pose.fingertips)
        for path in pose.finger_paths:
            points.extend(path)
        points.append(forward_kinematics(angles, op, config))
    if isinstance(target, CartesianPoint):
        points.append(target)
    reach = (config.l0 + config.l1 + config.l2 + config.l3) * 0.55
    points.extend([
        CartesianPoint(reach, 0.0, 0.0),
        CartesianPoint(0.0, reach, 0.0),
        CartesianPoint(0.0, 0.0, reach),
    ])
    axes = list(zip(*[(p.x, p.y, p.z) for p in points]))
    bounds = [(min(0.0, min(axis)), max(0.0, max(axis))) for axis in axes]
    view_span = max(max(hi - lo for lo, hi in bounds) * 1.08, 300.0)
    return cast(
        Limits,
        tuple(
            ((lo + hi - view_span) / 2.0, (lo + hi + view_span) / 2.0)
            for lo, hi in bounds
        ),
    )


def draw_robot(
    axis_view, angles: JointAngles, opening: float | None = 0.0,
    config: ra.RobotConfig = CONFIG, target: CartesianPoint | None = None,
    fixed_limits: Limits | None = None,
    grid_span: float | None = None,
) -> list:
    """Render the arm, the fixed L0 column and the coordinate triad."""
    return RobotView(axis_view, config).draw(
        angles, target=target, opening=opening, fixed_limits=fixed_limits,
        grid_span=grid_span,
    )
# =====================================================================
# 3. TKINTER WORKFLOW
# =====================================================================

JOINT3_CHOICES = ("auto", "down") + tuple(str(v) for v in range(-60, 151, 5))


def state_to_angles(state: dict) -> JointAngles:
    """The four arm angles and gripper roll; opening is stored separately."""
    return JointAngles(
        float(state["base"]), float(state["joint1"]),
        float(state["joint2"]), float(state["joint3"]),
        float(state["gripper_roll"]),
    )


def _pause_keyboard(app) -> None:
    """Pause jogging best-effort, including on lightweight test stand-ins."""
    stop = getattr(app, "_stop_keyboard", None)
    if stop is not None:
        stop(None)


class DumEApp:
    """One Tk window with command, pose, target, keyboard and pick-place modes."""

    # Widgets installed by the grid helpers; declared here so static analyzers
    # can see the attributes that ``setattr`` creates at runtime.
    v_base: _SpinField
    v_j1: _SpinField
    v_j2: _SpinField
    v_j3: _SpinField
    v_j4: _SpinField
    v_open: _SpinField
    v_roll: _SpinField
    v_x: _Field
    v_y: _Field
    v_z: _Field
    v_tgt_j3: ttk.Combobox
    v_mode: ttk.Combobox
    v_open_t: _SpinField
    v_roll_t: _SpinField
    pose_frame: ttk.LabelFrame
    pick_frame: ttk.LabelFrame
    pick_buttons: ttk.Frame
    pick_run_btn: ttk.Button
    pick_stop_btn: ttk.Button
    pick_clear_btn: ttk.Button
    pick_map_frame: ttk.LabelFrame
    pick_mirror_var: tk.BooleanVar
    pick_j3_var: tk.StringVar
    pick_j3_combo: ttk.Combobox
    pick_controller: Any
    zoom_in_btn: ttk.Button
    zoom_out_btn: ttk.Button
    zoom_fit_btn: ttk.Button
    _active_mode: Optional[str]

    def __init__(self, root: tk.Tk, config: ra.RobotConfig = CONFIG) -> None:
        self.root = root
        self.cfg = config
        root.title(
            f"DUM-E - L0={config.l0:g} L1={config.l1:g} L2={config.l2:g} "
            f"L3={config.l3:g} mm, {config.finger_count}-finger gripper"
        )
        root.geometry("1120x760")
        root.minsize(860, 600)

        self.state = ensure_state_file()
        self.keyboard_settings = kc.Settings(
            state=ROOT_STATE_FILE, mirror=STATE_FILE
        )
        self.keyboard_held: set[str] = set()
        self.keyboard = kc.KeyboardController(
            self.keyboard_settings,
            kc.HeldKeyReader(self.keyboard_held),
            printer=self._log,
        )
        # Opening Dum-E must not blindly overwrite the remembered pose.
        self.keyboard.last_written = dict(self.keyboard.startup_pose)
        self.keyboard_running = False
        self.keyboard_job: Optional[str] = None
        self.keyboard_last_tick = 0.0
        self.results: queue.Queue[tuple[int, dict | None, str | None]] = queue.Queue()
        self.model_requests: queue.Queue[tuple[int, str] | None] = queue.Queue(
            maxsize=MODEL_REQUEST_QUEUE_SIZE
        )
        self.request_token = 0
        self._closed = False
        self._active_mode: Optional[str] = None
        self._poll_job: Optional[str] = None

        self._build_app(root)

        self._angles: Optional[JointAngles] = state_to_angles(self.state)
        self._opening: float = float(self.state["gripper"])
        self._anim_frames: tuple = ()
        self._anim_openings: tuple = ()
        self._anim_limits = None
        self._anim_base_limits = None
        self.view_limits = None
        self.base_view_limits = None
        self.zoom_factor = 1.0
        self._anim_idx = 0
        self._anim_job = None
        self._anim_target = None
        self._anim_opening: Optional[float] = None
        self._anim_stop_requested = False
        self._anim_start = 0.0
        self._anim_tick = 0

        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.bind("<KeyRelease>", self._on_key_release)
        self.root.bind("<FocusOut>", self._on_focus_out)
        self.root.bind("<Unmap>", self._on_focus_out)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._draw(self._angles, opening=self._opening)
        self._poll_job = self.root.after(POLL_INTERVAL_MS, self._poll_results)
        self._model_worker_thread = threading.Thread(
            target=self._model_worker, name="dume-model-worker", daemon=True
        )
        self._model_worker_thread.start()

    # -- shared layout ------------------------------------------------
    @staticmethod
    def _grid_joint_field(parent, name: str, label: str, default: str,
                          limits: tuple[float, float], row: int, column: int,
                          owner) -> None:
        field = _SpinField(parent, label, default, limits)
        top = UI_PAD_Y + JOINT_TOP_PAD if row == 0 else UI_PAD_Y
        field.grid(row=row, column=column, sticky="w",
                   padx=(0, UI_PAD_X), pady=(top, UI_PAD_Y))
        setattr(owner, name, field)

    @staticmethod
    def _grid_compact_field(parent, name: str, label: str, default: str,
                            row: int, column: int, owner,
                            limits: Optional[tuple[float, float]] = None,
                            columnspan: int = 1) -> None:
        """Place a target field with the same metrics as the joint fields."""
        if limits is None:
            field = _Field(parent, label, default, width=JOINT_ENTRY_WIDTH,
                           pack=False, label_width=JOINT_LABEL_WIDTH,
                           font=VALUE_FONT, expand=False)
        else:
            field = _SpinField(parent, label, default, limits)
        top = UI_PAD_Y + JOINT_TOP_PAD if row == 0 else UI_PAD_Y
        field.grid(row=row, column=column, columnspan=columnspan, sticky="w",
                   padx=(0, UI_PAD_X), pady=(top, UI_PAD_Y))
        setattr(owner, name, field)

    @staticmethod
    def _grid_compact_combo(parent, name: str, label: str, values, default: str,
                            row: int, column: int, owner,
                            columnspan: int = 1) -> None:
        """Place a target combo with the same label/value metrics as joints."""
        cell = ttk.Frame(parent)
        cell.grid(row=row, column=column, columnspan=columnspan, sticky="w",
                  padx=(0, UI_PAD_X), pady=(UI_PAD_Y, UI_PAD_Y))
        ttk.Label(cell, text=label, width=JOINT_LABEL_WIDTH, anchor="w",
                  font=VALUE_FONT).pack(side="left")
        combo = ttk.Combobox(cell, values=values, width=JOINT_ENTRY_WIDTH,
                             state="readonly", font=VALUE_FONT)
        combo.set(default)
        combo.pack(side="left")
        setattr(owner, name, combo)

    def _target_values(self, parent, prefix: str, j3_name: Optional[str] = None):
        """Build the XYZ inputs as a compact grid matching ``_joint_values``."""
        grid = ttk.Frame(parent)
        for column in range(3):
            grid.columnconfigure(column, weight=1, uniform="target")
        j3_name = j3_name or f"{prefix}_tgt_j3"
        self._grid_compact_field(grid, f"{prefix}_x", "X (mm)", "300.0", 0, 0, self)
        self._grid_compact_field(grid, f"{prefix}_y", "Y (mm)", "120.0", 0, 1, self)
        self._grid_compact_field(grid, f"{prefix}_z", "Z (mm)", "150.0", 0, 2, self)
        self._grid_compact_combo(grid, j3_name, "J3 mode", JOINT3_CHOICES,
                                 "auto", 1, 0, self)
        self._grid_compact_combo(grid, f"{prefix}_mode", "J2 pose", ("up", "down"),
                                 "up", 1, 1, self)
        self._grid_compact_field(grid, f"{prefix}_open_t", "Grip 0..1", "0.0",
                                 1, 2, self, (0.0, 1.0))
        self._grid_compact_field(grid, f"{prefix}_roll_t", "J4 roll", "",
                                 2, 0, self, JOINT_LIMITS["gripper_roll"])
        ttk.Label(grid, text="blank = current roll", font=UI_FONT,
                  anchor="w").grid(row=2, column=1, columnspan=2, sticky="w",
                                   padx=(0, UI_PAD_X), pady=UI_PAD_Y)
        return grid

    def _joint_values(self, parent, prefix: str, base="45.0", j1="30.0",
                      j2="-20.0", j3="-60.0", roll="0.0", opening="0.0",
                      j3_name=None, j4_name=None, open_name=None,
                      roll_alias=None, compact=False):
        """Build the six editable values as one aligned ``3 x 2`` grid.

        ``compact`` is accepted for older callers; the panel is always compact.
        ``roll_alias`` keeps the old ``<prefix>_roll`` attribute working.
        """
        grid = ttk.Frame(parent)
        for column in range(3):
            grid.columnconfigure(column, weight=1, uniform="joint")

        j3_name = j3_name or f"{prefix}_j3"
        j4_name = j4_name or f"{prefix}_j4"
        open_name = open_name or f"{prefix}_open"
        roll_alias = roll_alias or f"{prefix}_roll"
        fields = (
            (f"{prefix}_base", "Base yaw", base, "base"),
            (f"{prefix}_j1", "J1 tilt", j1, "joint1"),
            (f"{prefix}_j2", "J2 tilt", j2, "joint2"),
            (j3_name, "J3 tilt", j3, "joint3"),
            (j4_name, "J4 roll", roll, "joint4"),
            (open_name, "Grip 0..1", opening, "opening"),
        )
        for index, (name, label, default, key) in enumerate(fields):
            limits = (
                (0.0, 1.0) if key == "opening"
                else JOINT_LIMITS[key]
            )
            self._grid_joint_field(grid, name, label, default, limits,
                                   index // 3, index % 3, self)
        setattr(self, roll_alias, getattr(self, j4_name))
        return grid

    def _angles_row(self, parent, prefix: str, **kwargs) -> None:
        """Backward-compatible wrapper around :meth:`_joint_values`."""
        self._joint_values(parent, prefix, **kwargs).pack(fill="x")

    def _read_angles(self, prefix: str) -> tuple[JointAngles, Optional[float]]:
        angles = JointAngles(
            _req_float(getattr(self, f"{prefix}_base"), "theta_base"),
            _req_float(getattr(self, f"{prefix}_j1"), "joint1"),
            _req_float(getattr(self, f"{prefix}_j2"), "joint2"),
            _req_float(getattr(self, f"{prefix}_j3"), "joint3"),
            _req_float(getattr(self, f"{prefix}_j4"), "joint4"),
        )
        if not check_joint_limits(angles, self.cfg):
            out_of_range = []
            for field, joint in ANGLE_JOINTS:
                value = getattr(angles, field)
                lo, hi = JOINT_RANGES[joint]
                if not lo <= value <= hi:
                    out_of_range.append(
                        f"{joint} {value:g} is outside {lo:g}..{hi:g}"
                    )
            raise ValueError(
                "Joint angles outside configured limits: "
                + "; ".join(out_of_range)
                + "."
            )
        return angles, _opt_opening(getattr(self, f"{prefix}_open"))

    # -- the single surface: command / joint angles / xyz target ------
    def _build_app(self, parent) -> None:
        """One window, one canvas, three ways to ask for a pose.

        Everything the old notebook carried now lives in one stack: a mode
        choice, the inputs for that mode, the buttons for that mode, and a
        single 3D canvas shared by all three. Only one input frame and one
        button row are packed at a time, so the mode swap is the same
        pack_forget trick the visualization tab already used.
        """
        tab = ttk.Frame(parent, padding=6)
        tab.pack(fill="both", expand=True)

        style = ttk.Style()
        style.configure("TButton", font=UI_FONT)
        style.configure("TRadiobutton", font=UI_FONT)
        style.configure("TLabelframe.Label", font=UI_FONT)

        # Mode choices and the active button row share one aligned header strip.
        header = ttk.Frame(tab)
        header.pack(fill="x", pady=(0, UI_PAD_Y))
        self.viz_mode = tk.StringVar(value="command")
        radios = ttk.Frame(header)
        radios.pack(side="left")
        for label, value in (("Command", "command"),
                             ("Joint angles", "angles"),
                             ("XYZ target", "target"),
                             ("Keyboard", "keyboard"),
                             ("Pick & place", "pick_place")):
            ttk.Radiobutton(radios, text=label, variable=self.viz_mode,
                            value=value, command=self._toggle_mode).pack(
                                side="left", padx=(0, 10))
        ttk.Separator(header, orient="vertical").pack(
            side="left", fill="y", padx=(2, 8))
        button_host = ttk.Frame(header)
        button_host.pack(side="right")
        zoom_host = ttk.Frame(header)
        zoom_host.pack(side="right", padx=(0, 8))
        self.zoom_in_btn = ttk.Button(
            zoom_host, text="Zoom in", command=lambda: self._zoom(ZOOM_IN_FACTOR),
            padding=(6, 2))
        self.zoom_in_btn.pack(side="left", padx=3)
        self.zoom_out_btn = ttk.Button(
            zoom_host, text="Zoom out",
            command=lambda: self._zoom(ZOOM_OUT_FACTOR), padding=(6, 2))
        self.zoom_out_btn.pack(side="left", padx=3)
        self.zoom_fit_btn = ttk.Button(
            zoom_host, text="Fit view", command=self._fit_view, padding=(6, 2))
        self.zoom_fit_btn.pack(side="left", padx=3)
        ttk.Separator(zoom_host, orient="vertical").pack(
            side="left", fill="y", padx=(6, 0))

        # -- input frames, one per mode
        self.cmd_frame = ttk.LabelFrame(tab, text="Tell Dum-E what to do",
                                        padding=(6, PANEL_TOP_PAD))
        self.cmd_text = tk.Text(self.cmd_frame, height=2, wrap="word",
                                font=("Segoe UI", 10))
        self.cmd_text.pack(side="left", fill="both", expand=True)
        self.cmd_text.bind("<Control-Return>", lambda _e: self.submit_command())

        self.viz_ang = ttk.LabelFrame(tab, text="Joint values",
                                      padding=(6, PANEL_TOP_PAD))
        self._angles_row(self.viz_ang, "v")

        self.viz_tgt = ttk.LabelFrame(tab, text="XYZ target",
                                       padding=(6, PANEL_TOP_PAD))
        self._target_values(self.viz_tgt, "v").pack(fill="x")

        self.keyboard_frame = ttk.LabelFrame(tab, text="Keyboard jog",
                                             padding=(6, PANEL_TOP_PAD))
        kc_header = ttk.Frame(self.keyboard_frame)
        kc_header.pack(fill="x")
        self.keyboard_mode_var = tk.StringVar(value="STOPPED")
        ttk.Label(kc_header, textvariable=self.keyboard_mode_var,
                  width=16, anchor="w", font=UI_FONT).pack(side="left")
        self.keyboard_dry_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(kc_header, text="Dry run",
                        variable=self.keyboard_dry_var,
                        command=self._toggle_keyboard_dry).pack(
                            side="left", padx=(8, 0))
        self.keyboard_keys_var = tk.StringVar(value="-")
        ttk.Label(kc_header, textvariable=self.keyboard_keys_var,
                  anchor="e", font=VALUE_FONT).pack(side="right")
        ttk.Label(self.keyboard_frame, text=kc.KEY_HELP, justify="left",
                  font=("Consolas", 9)).pack(anchor="nw", pady=(4, 0))

        self.pick_frame = ttk.LabelFrame(tab, text="Ball pick & place",
                                         padding=(6, PANEL_TOP_PAD))
        self.pick_mirror_var = tk.BooleanVar(value=False)
        ttk.Label(
            self.pick_frame,
            text=(
                "Click in the blue map to place the ball at that exact XY "
                "point and preview it.\n"
                "Run sequence keeps the spawn point but rolls a fresh drop "
                "point and 20-40 mm radius.\n"
                "J3 mode selects auto (95-1060 mm) or strict down "
                "(95-620 mm); far down picks hover inward but keep a "
                "vertical tool. World-fixed wrist roll is animated."
            ),
            justify="left", font=UI_FONT, wraplength=760,
        ).pack(anchor="w")
        self.pick_j3_var = tk.StringVar(value="auto")
        mode_row = ttk.Frame(self.pick_frame)
        ttk.Label(mode_row, text="J3 mode:", font=UI_FONT).pack(side="left")
        mode_combo = ttk.Combobox(
            mode_row, values=pick_gui.JOINT3_MODES, state="readonly",
            textvariable=self.pick_j3_var, width=8, font=UI_FONT,
        )
        mode_combo.pack(side="left", padx=(4, 0))
        self.pick_j3_combo = mode_combo
        mode_combo.bind(
            "<<ComboboxSelected>>",
            lambda _event: self.pick_controller.set_joint3_mode(
                self.pick_j3_var.get()
            ),
        )
        mode_row.pack(anchor="w", pady=(4, 0))
        ttk.Checkbutton(
            self.pick_frame,
            text="Mirror to servo (moves hardware)",
            variable=self.pick_mirror_var,
        ).pack(anchor="w", pady=(4, 0))
        ttk.Label(
            self.pick_frame,
            text=("Off: only mind/robot_state.json is written.  "
                  "On: root robot_state.json is written too."),
            foreground="#8a2b2b", font=UI_FONT, wraplength=760,
        ).pack(anchor="w")

        # -- button rows, one per mode
        self.cmd_buttons = ttk.Frame(button_host)
        ttk.Button(self.cmd_buttons, text="Send  (Ctrl+Enter)",
                   command=self.submit_command,
                   padding=(6, 2)).pack(side="left", padx=3)
        self.cmd_stop_btn = ttk.Button(self.cmd_buttons, text="Stop",
                                       command=self.stop_now, padding=(6, 2))
        self.cmd_stop_btn.pack(side="left", padx=3)

        self.viz_buttons = ttk.Frame(button_host)
        self.viz_plot_btn = ttk.Button(self.viz_buttons, text="Plot",
                                       command=self._do_viz_plot, padding=(6, 2))
        self.viz_plot_btn.pack(side="left", padx=3)
        ttk.Button(self.viz_buttons, text="Clear", command=self._viz_clear,
                   padding=(6, 2)).pack(side="left", padx=3)
        self.viz_anim_btn = ttk.Button(self.viz_buttons, text="Animate",
                                       command=self._anim_run, padding=(6, 2))
        self.viz_anim_btn.pack(side="left", padx=3)

        self.keyboard_buttons = ttk.Frame(button_host)
        self.keyboard_run_btn = ttk.Button(
            self.keyboard_buttons, text="Start",
            command=self._toggle_keyboard, padding=(6, 2))
        self.keyboard_run_btn.pack(side="left", padx=3)
        ttk.Button(self.keyboard_buttons, text="Reset (R)",
                   command=self._keyboard_reset, padding=(6, 2)).pack(
                       side="left", padx=3)
        ttk.Button(self.keyboard_buttons, text="Home (H)",
                   command=self._keyboard_home, padding=(6, 2)).pack(
                       side="left", padx=3)
        ttk.Button(self.keyboard_buttons, text="Print (P)",
                   command=self._keyboard_print, padding=(6, 2)).pack(
                       side="left", padx=3)

        self.pick_buttons = ttk.Frame(button_host)
        self.pick_run_btn = ttk.Button(
            self.pick_buttons, text="Run sequence", state="disabled",
            command=lambda: self.pick_controller.run(), padding=(6, 2))
        self.pick_run_btn.pack(side="left", padx=3)
        self.pick_stop_btn = ttk.Button(
            self.pick_buttons, text="Stop", state="disabled",
            command=lambda: self.pick_controller.stop(), padding=(6, 2))
        self.pick_stop_btn.pack(side="left", padx=3)
        self.pick_clear_btn = ttk.Button(
            self.pick_buttons, text="Clear selection", state="disabled",
            command=lambda: self.pick_controller.reset(), padding=(6, 2))
        self.pick_clear_btn.pack(side="left", padx=3)

        self.cmd_status = tk.StringVar(value="Ready")
        ttk.Label(tab, textvariable=self.cmd_status, anchor="w",
                  font=UI_FONT).pack(fill="x", pady=(2, 0))

        # -- the one canvas, plus the pose and activity side pane
        panes = ttk.Panedwindow(tab, orient="horizontal")
        self.viz_panes = panes
        panes.pack(fill="both", expand=True, pady=(UI_PAD_Y, 0))
        canvas_frame = ttk.Frame(panes)
        side = ttk.Frame(panes, padding=(UI_PAD_X, 0, 0, 0))
        panes.add(canvas_frame, weight=6)
        panes.add(side, weight=1)

        self.viz_fig = _new_figure((7.2, 4.6))
        self.viz_ax = self.viz_fig.add_subplot(111, projection="3d")
        # Let the 3-D view use more of the canvas while leaving tick labels.
        self.viz_fig.subplots_adjust(left=0.03, right=0.985,
                                     bottom=0.03, top=0.97)
        self.viz_canvas = _new_canvas(self.viz_fig, canvas_frame)
        canvas_widget = self.viz_canvas.get_tk_widget()
        canvas_widget.bind("<MouseWheel>", self._on_mouse_wheel)
        canvas_widget.bind(
            "<Button-4>", lambda event: self._zoom(ZOOM_IN_FACTOR)
        )
        canvas_widget.bind(
            "<Button-5>", lambda event: self._zoom(ZOOM_OUT_FACTOR)
        )
        _new_toolbar(self.viz_canvas, canvas_frame)
        self.viz_view = RobotView(self.viz_ax, self.cfg)

        # The pick-place map lives in the side pane, so the mode keeps the one
        # shared 3D canvas instead of opening a second window.
        self.pick_map_frame = ttk.LabelFrame(side, text="Spawn map", padding=4)
        self.pick_map_fig, self.pick_map_ax = pick_gui.make_map_figure()
        self.pick_map_canvas = pick_gui.new_map_canvas(
            self.pick_map_fig, master=self.pick_map_frame
        )
        pick_gui.draw_reachability_map(self.pick_map_ax, None)
        self.pick_map_fig.tight_layout(pad=0.4)
        # The Matplotlib canvas does not appear in the side pane until its Tk
        # widget is managed; the frame alone is just an empty label frame.
        self.pick_map_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.pick_map_canvas.draw_idle()
        self.pick_map_canvas.mpl_connect(
            "button_press_event", self._on_pick_map_click
        )

        def draw_pick_pose(angles, opening) -> None:
            self._draw(
                angles, opening, None, pick_gui.VIEW_3D_LIMITS,
                grid_span=span(pick_gui.VIEW_3D_LIMITS),
            )

        def refresh_pick_state(state: dict) -> None:
            self.state = state
            self._refresh_pose_labels()

        self.pick_controller = pick_gui.PickPlaceController(
            root=self.root,
            config=self.cfg,
            view=self.viz_view,
            canvas=self.viz_canvas,
            map_ax=self.pick_map_ax,
            map_canvas=self.pick_map_canvas,
            run_btn=self.pick_run_btn,
            stop_btn=self.pick_stop_btn,
            clear_btn=self.pick_clear_btn,
            status=self.cmd_status,
            mirror_var=self.pick_mirror_var,
            draw_pose=draw_pick_pose,
            on_state_write=refresh_pick_state,
            home_angles=getattr(self, "_angles", None) or pick_gui.HOME_ANGLES,
            joint3_mode=self.pick_j3_var.get(),
            on_reach_change=self._redraw_pick_reach,
        )

        pose_frame = ttk.LabelFrame(side, text="Remembered pose", padding=6)
        self.pose_frame = pose_frame
        pose_frame.pack(fill="x")
        pose_grid = ttk.Frame(pose_frame)
        pose_grid.pack(fill="x")
        pose_grid.columnconfigure(0, weight=1)
        self.pose_labels: dict[str, ttk.Label] = {}
        for row, key in enumerate(POSE_KEYS):
            ttk.Label(pose_grid, text=POSE_LABELS[key], width=6,
                      anchor="w", font=UI_FONT).grid(
                          row=row, column=0, sticky="w", pady=1)
            label = ttk.Label(pose_grid, text="-", font=VALUE_FONT,
                              anchor="e")
            label.grid(row=row, column=1, sticky="e", pady=1)
            self.pose_labels[key] = label

        log_frame = ttk.LabelFrame(side, text="Activity", padding=6)
        log_frame.pack(fill="both", expand=True, pady=(UI_PAD_Y * 2, 0))
        # A narrow text widget keeps the side pane compact so the 3-D canvas
        # gets the space instead of an 80-column default Text request.
        self.cmd_log = tk.Text(log_frame, height=8, width=28,
                               state="disabled", wrap="word", font=UI_FONT)
        bar = ttk.Scrollbar(log_frame, command=self.cmd_log.yview)
        self.cmd_log.configure(yscrollcommand=bar.set)
        self.cmd_log.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")

        self._toggle_mode()
        self._refresh_pose_labels()

    def _toggle_mode(self) -> None:
        """Show only the input frame and buttons that belong to this mode."""
        previous = getattr(self, "_active_mode", None)
        mode = self.viz_mode.get()
        if previous == "pick_place" and mode != "pick_place":
            self._exit_pick_mode()
        if mode != "keyboard":
            _pause_keyboard(self)

        frames = (getattr(self, "cmd_frame", None),
                  getattr(self, "viz_ang", None),
                  getattr(self, "viz_tgt", None),
                  getattr(self, "keyboard_frame", None),
                  getattr(self, "pick_frame", None))
        for frame in frames:
            if frame is not None:
                frame.pack_forget()
        button_rows = (getattr(self, "cmd_buttons", None),
                       getattr(self, "viz_buttons", None),
                       getattr(self, "keyboard_buttons", None),
                       getattr(self, "pick_buttons", None))
        for buttons in button_rows:
            if buttons is not None:
                buttons.pack_forget()
        map_frame = getattr(self, "pick_map_frame", None)
        if map_frame is not None:
            map_frame.pack_forget()
        for zoom_btn in (getattr(self, "zoom_in_btn", None),
                         getattr(self, "zoom_out_btn", None),
                         getattr(self, "zoom_fit_btn", None)):
            if zoom_btn is not None:
                zoom_btn.configure(state="normal")

        if mode == "command":
            self.cmd_frame.pack(fill="x", pady=(UI_PAD_Y, 0),
                                before=self.viz_panes)
            self.cmd_buttons.pack(side="left")
        elif mode == "angles":
            self.viz_ang.pack(fill="x", pady=(UI_PAD_Y, 0),
                              before=self.viz_panes)
            self.viz_buttons.pack(side="left")
        elif mode == "target":
            self.viz_tgt.pack(fill="x", pady=(UI_PAD_Y, 0),
                              before=self.viz_panes)
            self.viz_buttons.pack(side="left")
        elif mode == "keyboard":
            frame = getattr(self, "keyboard_frame", None)
            buttons = getattr(self, "keyboard_buttons", None)
            if frame is not None:
                frame.pack(fill="x", pady=(UI_PAD_Y, 0),
                           before=self.viz_panes)
            if buttons is not None:
                buttons.pack(side="left")
            if hasattr(self, "_prepare_keyboard"):
                self._prepare_keyboard()
        elif mode == "pick_place":
            self.pick_frame.pack(fill="x", pady=(UI_PAD_Y, 0),
                                 before=self.viz_panes)
            self.pick_buttons.pack(side="left")
            if map_frame is not None:
                pose_frame = getattr(self, "pose_frame", None)
                if pose_frame is None:
                    map_frame.pack(fill="x")
                else:
                    map_frame.pack(fill="x", before=pose_frame)
            for zoom_btn in (getattr(self, "zoom_in_btn", None),
                             getattr(self, "zoom_out_btn", None),
                             getattr(self, "zoom_fit_btn", None)):
                if zoom_btn is not None:
                    zoom_btn.configure(state="disabled")
            self._enter_pick_mode()
        self._active_mode = mode

    def _redraw_pick_reach(self, mode: str, radius: float) -> None:
        """Rebuild the 3D reach ring when the J3 approach mode changes."""
        view = getattr(self, "viz_view", None)
        if view is None:
            return
        view.clear()
        ax = getattr(self, "viz_ax", None)
        if ax is not None:
            pick_gui.draw_3d_reach_boundary(ax, outer_radius=radius)
            pick_gui.draw_3d_simulation_frame(ax)
        controller = getattr(self, "pick_controller", None)
        home = (
            getattr(controller, "home_angles", pick_gui.HOME_ANGLES)
            if controller is not None else pick_gui.HOME_ANGLES
        )
        self._draw(
            home, pick_gui.HOME_OPENING, None, pick_gui.VIEW_3D_LIMITS,
            grid_span=span(pick_gui.VIEW_3D_LIMITS),
        )
        canvas = getattr(self, "viz_canvas", None)
        if canvas is not None:
            canvas.draw_idle()

    def _enter_pick_mode(self) -> None:
        """Draw the fixed-scale pick-place decorations on the shared canvas."""
        controller = getattr(self, "pick_controller", None)
        radius = pick_gui.reach_radius_for(
            getattr(controller, "joint3_mode", "auto")
        )
        view = getattr(self, "viz_view", None)
        if view is not None:
            self._cancel_anim_job()
            view.draw_pick_place(
                zones=pick_gui.ZONES, ball=None, ball_radius=ra.BALL_RADIUS_MM
            )
            view.clear()
            ax = getattr(self, "viz_ax", None)
            if ax is not None:
                pick_gui.draw_3d_reach_boundary(ax, outer_radius=radius)
                pick_gui.draw_3d_simulation_frame(ax)
            canvas = getattr(self, "viz_canvas", None)
            if canvas is not None:
                canvas.draw_idle()
        if controller is not None:
            controller.reset()
        map_canvas = getattr(self, "pick_map_canvas", None)
        if map_canvas is not None:
            map_canvas.draw_idle()

    def _exit_pick_mode(self) -> None:
        """Stop the sequence and remove its tray/ball from the shared view."""
        controller = getattr(self, "pick_controller", None)
        if controller is not None:
            controller.stop("Pick & place paused.")
        view = getattr(self, "viz_view", None)
        if view is not None:
            view.draw_pick_place(zones=(), ball=None)
        angles = getattr(self, "_angles", None)
        if angles is not None:
            self._draw(angles, getattr(self, "_opening", None), None)

    def _log(self, message: str) -> None:
        self.cmd_log.configure(state="normal")
        self.cmd_log.insert("end", f"{time.strftime('%H:%M:%S')}  {message}\n")
        self.cmd_log.see("end")
        self.cmd_log.configure(state="disabled")

    def _on_pick_map_click(self, event) -> None:
        """Forward map clicks to the shared pick-place controller."""
        controller = getattr(self, "pick_controller", None)
        if controller is not None:
            controller.on_map_click(event)

    # -- keyboard jogging ----------------------------------------------
    @staticmethod
    def _focus_is_text_entry(widget) -> bool:
        """True when keys belong to a text/entry widget, not the arm."""
        if widget is None:
            return False
        try:
            element_class = widget.winfo_class()
        except (AttributeError, tk.TclError):
            return False
        return element_class in {
            "Text", "Entry", "TEntry", "Spinbox", "TSpinbox", "TCombobox",
        }

    def _on_key_press(self, event: tk.Event) -> Optional[str]:
        if self.viz_mode.get() != "keyboard" or not self.keyboard_running:
            return None
        if self._focus_is_text_entry(event.widget):
            return None
        key = kc.normalize_keysym(event.keysym)
        if key is None:
            return None
        self.keyboard_held.add(key)
        if key in kc.SCROLL_KEYS:
            return "break"
        return None

    def _on_key_release(self, event: tk.Event) -> Optional[str]:
        if self.viz_mode.get() != "keyboard":
            return None
        key = kc.normalize_keysym(event.keysym)
        if key is None:
            return None
        # Always discard, even if focus moved into a text field mid-hold.
        self.keyboard_held.discard(key)
        if (
            key in kc.SCROLL_KEYS
            and not self._focus_is_text_entry(event.widget)
        ):
            return "break"
        return None

    def _on_focus_out(self, event: Optional[tk.Event] = None) -> None:
        self.keyboard_held.clear()
        if hasattr(self.keyboard, "clear_edges"):
            self.keyboard.clear_edges()
        self._refresh_keyboard_status()

    def _refresh_keyboard_status(self) -> None:
        controller = getattr(self, "keyboard", None)
        if controller is None:
            return
        held = getattr(self, "keyboard_held", set())
        keys_var = getattr(self, "keyboard_keys_var", None)
        if keys_var is not None:
            keys_var.set(", ".join(sorted(held)) or "-")
        mode_var = getattr(self, "keyboard_mode_var", None)
        if mode_var is not None:
            running = bool(getattr(self, "keyboard_running", False))
            mode = "RUNNING" if running else "STOPPED"
            if getattr(controller, "home_target", None) is not None:
                mode += "  HOME"
            settings = getattr(self, "keyboard_settings", None)
            if settings is not None and settings.dry_run:
                mode += "  DRY"
            mode_var.set(mode)

    def _refresh_keyboard_pose(self) -> None:
        self.state = dict(self.keyboard.pose)
        self._refresh_pose_labels()
        self._draw(
            state_to_angles(self.keyboard.pose),
            opening=self.keyboard.pose["gripper"],
        )

    def _prepare_keyboard(self) -> None:
        pose = {joint: float(self.state[joint]) for joint in kc.JOINTS}
        self.keyboard.pose = pose
        self.keyboard.home_target = None
        self.keyboard.last_written = dict(pose)
        self.keyboard.clear_edges()
        self.keyboard_held.clear()
        self._refresh_keyboard_status()

    def _toggle_keyboard(self) -> None:
        if self.keyboard_running:
            self._stop_keyboard("Keyboard jog paused. Last written pose kept.")
        else:
            self._start_keyboard()

    def _start_keyboard(self) -> None:
        if self.keyboard_running:
            return
        self._prepare_keyboard()
        self.keyboard_running = True
        self.keyboard_held.clear()
        self.keyboard.clear_edges()
        self.keyboard_last_tick = time.perf_counter()
        button = getattr(self, "keyboard_run_btn", None)
        if button is not None:
            button.configure(text="Stop")
        self.cmd_status.set(
            "Keyboard jogging. Click the window first, then hold keys."
        )
        self._refresh_keyboard_status()
        self._schedule_keyboard()

    def _stop_keyboard(
        self,
        message: Optional[str] = "Keyboard jog stopped.",
        show_error: bool = False,
    ) -> None:
        controller = getattr(self, "keyboard", None)
        if controller is None:
            return
        job = getattr(self, "keyboard_job", None)
        root = getattr(self, "root", None)
        if job is not None and root is not None:
            try:
                root.after_cancel(job)
            except tk.TclError:
                pass
            self.keyboard_job = None
        self.keyboard_running = False
        held = getattr(self, "keyboard_held", None)
        if held is not None:
            held.clear()
        if hasattr(controller, "clear_edges"):
            controller.clear_edges()
        button = getattr(self, "keyboard_run_btn", None)
        if button is not None:
            button.configure(text="Start")
        status = getattr(self, "cmd_status", None)
        if message is not None and status is not None:
            status.set(message)
        self._refresh_keyboard_status()
        if show_error:
            error_options: dict[str, Any] = {} if root is None else {"parent": root}
            messagebox.showerror(
                "DUM-E keyboard", message or "Keyboard stopped", **error_options
            )

    def _schedule_keyboard(self) -> None:
        if self.keyboard_job is not None or not self.keyboard_running:
            return
        delay = max(1, int(self.keyboard_settings.poll * 1000))
        self.keyboard_job = self.root.after(delay, self._keyboard_tick)

    def _keyboard_tick(self) -> None:
        self.keyboard_job = None
        if not self.keyboard_running or self.viz_mode.get() != "keyboard":
            return
        now = time.perf_counter()
        dt = min(now - self.keyboard_last_tick, 0.25)
        self.keyboard_last_tick = now
        if not self.keyboard.tick(dt):
            self._stop_keyboard("Stopped by keyboard. Last written pose kept.")
            return
        changed = (
            self.keyboard.last_written is None
            or kc.pose_changed(self.keyboard.pose, self.keyboard.last_written)
        )
        if changed and not self.keyboard_settings.dry_run:
            try:
                kc.write_state_files(
                    self.keyboard.pose,
                    self.keyboard_settings.state,
                    self.keyboard_settings.mirror,
                )
            except (OSError, RuntimeError) as error:
                self._stop_keyboard(f"Write failed: {error}", show_error=True)
                return
            self.keyboard.last_written = dict(self.keyboard.pose)
        self._refresh_keyboard_pose()
        self._refresh_keyboard_status()
        self._schedule_keyboard()

    def _keyboard_reset(self) -> None:
        self.keyboard.reset()
        self.cmd_status.set("Reset to the pose captured when Dum-E opened.")
        self._refresh_keyboard_pose()
        self._refresh_keyboard_status()

    def _keyboard_home(self) -> None:
        self.keyboard.go_home()
        self.cmd_status.set("Moving smoothly to the home pose.")
        self._refresh_keyboard_pose()
        self._refresh_keyboard_status()

    def _keyboard_print(self) -> None:
        self.keyboard.print_pose()

    def _toggle_keyboard_dry(self) -> None:
        self.keyboard_settings.dry_run = bool(self.keyboard_dry_var.get())
        self.cmd_status.set(
            "Dry run: no state files will be written."
            if self.keyboard_settings.dry_run
            else "Live writes enabled."
        )
        self._refresh_keyboard_status()

    def _refresh_pose_labels(self) -> None:
        for key in POSE_KEYS:
            value = self.state["gripper_roll"] if key == "joint4" else self.state[key]
            unit = "" if key == "gripper" else "°"
            digits = ".2f" if key == "gripper" else "g"
            self.pose_labels[key].configure(text=f"{value:{digits}}{unit}")

    def _persist_visual_pose(self, angles: Optional[JointAngles] = None,
                             opening: Optional[float] = None) -> None:
        resolved_angles = self._angles if angles is None else angles
        if resolved_angles is None:
            return
        if opening is None:
            opening = (
                self._opening
                if angles is None and self._opening is not None
                else self.cfg.gripper_opening
            )
        pose = {
            "base": resolved_angles.theta_base,
            "joint1": resolved_angles.joint1,
            "joint2": resolved_angles.joint2,
            "joint3": resolved_angles.joint3,
            "gripper_roll": resolved_angles.joint4,
            "gripper": float(opening),
        }
        save_pose_state(pose)
        self.state = pose
        self._refresh_pose_labels()

    def submit_command(self) -> None:
        _pause_keyboard(self)
        prompt = self.cmd_text.get("1.0", "end").strip()
        if not prompt:
            return
        self.cmd_text.delete("1.0", "end")
        self.request_token += 1
        token = self.request_token
        self.cmd_status.set("Thinking...")
        self._log(f"you: {prompt}")

        local = build_local_command(prompt)
        if local is not None:
            self._apply_command(local, "parser")
            return

        self._log("parser was not sure - asking the model")
        self._queue_model_request(token, prompt)

    def _queue_model_request(self, token: int, prompt: str) -> None:
        try:
            self.model_requests.put_nowait((token, prompt))
        except queue.Full:
            try:
                self.model_requests.get_nowait()
            except queue.Empty:
                pass
            self.model_requests.put_nowait((token, prompt))

    def _model_worker(self) -> None:
        while True:
            request = self.model_requests.get()
            if request is None:
                return
            token, prompt = request
            try:
                self.results.put((token, ask_model(prompt), None))
            except Exception as exc:  # surfaced in the UI, never crashes the window
                self.results.put((token, None, str(exc)))

    def _poll_results(self) -> None:
        try:
            while True:
                token, command, error = self.results.get_nowait()
                if token != self.request_token:
                    continue
                if error is not None:
                    self.cmd_status.set("Model error - arm unchanged")
                    self._log(f"model error: {error}")
                elif command is not None:
                    self._apply_command(command, "model")
        except queue.Empty:
            pass
        except Exception as exc:
            self._log(f"model result error: {exc}")
        finally:
            if not self._closed:
                try:
                    self._poll_job = self.root.after(POLL_INTERVAL_MS, self._poll_results)
                except tk.TclError:
                    pass

    def _apply_command(self, command: dict, source: str) -> None:
        """Persist the command, fold it into the pose, and animate there."""
        _pause_keyboard(self)
        if not is_valid_command(command):
            messagebox.showerror("DUM-E", "That command failed angle validation.",
                                 parent=self.root)
            return
        save_command(command)
        # Log the same absolute pose that went to the file, so what the user
        # reads here is exactly what the arm was told to hold.
        self._log(f"{command['action']} ({source}): "
                  f"{json.dumps(absolute_command(command), separators=(',', ':'))}")

        if command["action"] == "help":
            self._log(HELP_TEXT)
            self.cmd_status.set("Ready")
            return
        if command["action"] == "status":
            self._log("pose: " + json.dumps(self.state, separators=(",", ":")))
            self.cmd_status.set("Status")
            return
        if command["action"] == "stop":
            self._anim_stop()
            self.cmd_status.set("Stopped")
            return

        save_state(command)
        self.state = load_state()
        self._refresh_pose_labels()
        goal = state_to_angles(self.state)
        target_opening = float(self.state["gripper"])
        start_opening = (self._opening if self._opening is not None
                         else self.cfg.gripper_opening)
        # Animating a pose the arm is already holding would just burn a second
        # of redraws, so only move when the pose OR the grip opening changes
        # (opening the fingers is itself a motion worth animating).
        pose_changed = self._angles is None or not _same_pose(self._angles, goal)
        opening_changed = abs(target_opening - start_opening) > 1e-6
        animate = pose_changed or opening_changed
        self._goto_viz_angles(goal, target_opening, animate=animate,
                              from_opening=start_opening)
        # Movement and home have no other exit, so they have to clear the
        # "Thinking..." that submit_command set. Without this the line stayed
        # stuck on Thinking even though the parser had answered instantly.
        self.cmd_status.set("Home" if command["action"] == "home" else "Moved")

    def stop_now(self) -> None:
        _pause_keyboard(self)
        self.request_token += 1  # ignore any model answer still in flight
        self._anim_stop()
        self.cmd_status.set("Stopped")

    def _resolve_viz_pose(self):
        mode = self.viz_mode.get()
        if mode == "angles":
            angles, opening = self._read_angles("v")
            return angles, None, opening
        if mode == "command":
            # Plot and Animate are hidden in command mode, so this is only
            # reachable by a stray call. Fall back to the remembered pose
            # rather than silently reading the hidden XYZ fields.
            return self._angles or state_to_angles(self.state), None, self._opening
        x = _req_float(self.v_x, "x")
        y = _req_float(self.v_y, "y")
        z = _req_float(self.v_z, "z")
        raw_j3 = self.v_tgt_j3.get().strip()
        j3 = raw_j3 if raw_j3 in ("auto", "down") else float(raw_j3)
        opening = _opt_opening(self.v_open_t)
        roll_text = self.v_roll_t.get().strip()
        roll = (
            float(roll_text) if roll_text
            else (self._angles.joint4 if self._angles is not None else 0.0)
        )
        target = CartesianPoint(x, y, z)
        angles = inverse_kinematics(x, y, z, joint2_up=self.v_mode.get() != "down",
                                    config=self.cfg, opening=opening, joint3=j3,
                                    gripper_roll=roll)
        return angles, target, opening

    def _limits_for_pose(self, angles: JointAngles, target=None,
                         opening: Optional[float] = None):
        """Compute the unzoomed, origin-centred view box for one pose."""
        config = getattr(self, "cfg", CONFIG)
        op = config.gripper_opening if opening is None else opening
        return origin_centered_limits(
            animation_limits((angles,), op, target, config)
        )

    def _grid_span(self) -> Optional[float]:
        """Unzoomed view span that fixes grid spacing and guide lengths."""
        base = (
            getattr(self, "_anim_base_limits", None)
            or getattr(self, "base_view_limits", None)
        )
        return span(base) if base else None

    def _ensure_view_limits(
        self,
        angles: JointAngles | None = None,
        target: CartesianPoint | None = None,
        opening: Optional[float] = None,
    ) -> Limits:
        """Create the persistent view box on first draw, preserving zoom."""
        if self.view_limits is None or self.base_view_limits is None:
            state = getattr(self, "state", DEFAULT_STATE)
            pose = angles or getattr(self, "_angles", None) or state_to_angles(state)
            base = self._limits_for_pose(pose, target, opening)
            self.base_view_limits = base
            self.view_limits = zoom_limits(base, self.zoom_factor)
        limits = self.view_limits
        assert limits is not None
        return limits

    def _redraw_current_pose(self) -> None:
        """Apply a new zoom immediately without waiting for a new command."""
        canvas = getattr(self, "viz_canvas", None)
        if canvas is not None:
            canvas.draw_idle()
        angles = getattr(self, "_angles", None)
        if angles is None:
            return
        self._draw(angles, getattr(self, "_opening", None), None)

    def _on_mouse_wheel(self, event: tk.Event) -> None:
        if event.delta > 0:
            self._zoom(ZOOM_IN_FACTOR)
        elif event.delta < 0:
            self._zoom(ZOOM_OUT_FACTOR)

    def _zoom(self, factor: float) -> None:
        """Zoom the view about the arm origin, keeping the planes aligned."""
        self._ensure_view_limits()
        current = self.view_limits
        base = self.base_view_limits
        if current is None or base is None:
            return
        candidate = zoom_within_bounds(current, base, factor)
        if candidate is None:
            return
        self.view_limits = candidate
        self.zoom_factor *= factor
        anim_base = getattr(self, "_anim_base_limits", None)
        if anim_base is not None:
            self._anim_limits = zoom_limits(anim_base, self.zoom_factor)
        self._redraw_current_pose()

    def _fit_view(self) -> None:
        """Restore the unzoomed view box."""
        self._ensure_view_limits()
        base = self.base_view_limits
        if base is None:
            return
        self.zoom_factor = 1.0
        self.view_limits = base
        if getattr(self, "_anim_base_limits", None) is not None:
            self._anim_limits = self._anim_base_limits
        self._redraw_current_pose()

    def _do_viz_plot(self) -> None:
        _pause_keyboard(self)
        try:
            angles, target, opening = self._resolve_viz_pose()
        except ValueError as exc:
            messagebox.showerror("DUM-E", str(exc))
            return
        # Persist the solved/entered target before any redraw; plotting is not
        # a motion step and must not gate the state file.
        self._persist_visual_pose(angles, opening)
        self._draw(angles, opening=opening, target=target)

    def _viz_clear(self) -> None:
        self.viz_view.clear()
        self.viz_canvas.draw_idle()

    def _draw(self, angles: JointAngles, opening: Optional[float] = None, target=None,
              fixed_limits=None, grid_span: Optional[float] = None) -> None:
        if fixed_limits is None:
            fixed_limits = self._ensure_view_limits(angles, target, opening)
        if grid_span is None:
            grid_span = self._grid_span()
        self.viz_view.draw(
            angles, opening, target, fixed_limits, grid_span
        )
        self.viz_canvas.draw_idle()
        self._angles = angles
        self._opening = self.cfg.gripper_opening if opening is None else opening

    # -- animation ----------------------------------------------------
    def _cancel_anim_job(self) -> None:
        """Drop a pending frame so a new move cannot leave two timers running."""
        if self._anim_job is not None:
            try:
                self.root.after_cancel(self._anim_job)
            except tk.TclError:
                pass
            self._anim_job = None

    def _start_animation(self, goal: JointAngles, opening: Optional[float],
                         target: Any, from_opening: Optional[float],
                         start: Optional[JointAngles] = None) -> None:
        """Prepare the frames and start a wall-clock paced animation.

        The timer targets one tick every ``VIZ_ANIM_FRAME_MS``. If a redraw takes
        longer, the next tick is due immediately and the step below jumps to
        the right frame; the move still takes the same time and never queues up
        stale frames.
        """
        self._cancel_anim_job()
        target_opening = self.cfg.gripper_opening if opening is None else opening
        if from_opening is None:
            from_opening = target_opening
        start_angles = start if start is not None else (self._angles or goal)
        self._anim_frames = interpolate_joints(start_angles, goal)
        self._anim_openings = interpolate_opening(
            from_opening, target_opening, len(self._anim_frames)
        )
        self._anim_base_limits = origin_centered_limits(
            animation_limits(
                self._anim_frames, self._anim_openings, target, self.cfg
            )
        )
        self._anim_limits = zoom_limits(self._anim_base_limits, self.zoom_factor)
        if self.view_limits is None:
            self.base_view_limits = self._anim_base_limits
            self.view_limits = self._anim_limits
        self._anim_idx = 0
        self._anim_target = target
        self._anim_opening = target_opening
        self._anim_stop_requested = False
        self._anim_start = time.perf_counter()
        self._anim_tick = 1
        self.viz_anim_btn.configure(text="Stop")
        self.viz_plot_btn.configure(state="disabled")
        self._anim_step()

    def _anim_run(self) -> None:
        _pause_keyboard(self)
        if self._anim_job is not None:
            self._anim_stop()
            return
        try:
            goal, target, opening = self._resolve_viz_pose()
        except ValueError as exc:
            messagebox.showerror("DUM-E", str(exc))
            return
        # The target is the arm's commanded pose. Save it immediately, before
        # interpolation or the first animation frame begins.
        self._persist_visual_pose(goal, opening)
        start = self._angles or state_to_angles(self.state)
        start_opening = (self._opening if self._opening is not None
                         else self.cfg.gripper_opening)
        target_opening = self.cfg.gripper_opening if opening is None else opening
        if _same_pose(start, goal) and abs(target_opening - start_opening) <= 1e-6:
            self._draw(goal, opening, target)
            messagebox.showinfo(
                "DUM-E",
                "Start and target poses are identical, so there is nothing to\n"
                "animate. Change the inputs and try again.",
            )
            return
        self._start_animation(goal, opening, target, start_opening, start=start)

    def _anim_step(self) -> None:
        if not self._anim_frames or self._anim_stop_requested:
            self._anim_finish()
            return
        frame_count = len(self._anim_frames)
        duration_ms = (frame_count - 1) * VIZ_ANIM_FRAME_MS
        elapsed_ms = (time.perf_counter() - self._anim_start) * 1000.0
        progress = min(1.0, elapsed_ms / duration_ms) if duration_ms > 0 else 1.0
        index = min(int(progress * (frame_count - 1)), frame_count - 1)
        self._anim_idx = index + 1
        self._draw(self._anim_frames[index], self._anim_openings[index],
                   self._anim_target, self._anim_limits)
        if index >= frame_count - 1:
            self._anim_finish()
            return

        # Aim at the next absolute tick, not "N ms after this draw finished".
        # A slow frame therefore costs a skipped frame, not a slower animation.
        self._anim_tick = max(self._anim_tick, index + 1)
        next_at = self._anim_start + self._anim_tick * VIZ_ANIM_FRAME_MS / 1000.0
        delay_ms = max(0.0, (next_at - time.perf_counter()) * 1000.0)
        if self._anim_stop_requested:
            return
        try:
            self._anim_job = self.root.after(int(delay_ms), self._anim_step)
        except tk.TclError:
            self._anim_finish()

    def _anim_stop(self) -> None:
        self._anim_stop_requested = True
        self._cancel_anim_job()
        self._anim_finish()

    def _anim_finish(self) -> None:
        self._anim_job = None
        canvas = getattr(self, "viz_canvas", None)
        if canvas is not None:
            canvas.draw_idle()
        self.viz_anim_btn.configure(text="Animate")
        self.viz_plot_btn.configure(state="normal")
        if getattr(self, "_anim_base_limits", None) is not None:
            self.base_view_limits = self._anim_base_limits
            self.view_limits = self._anim_limits

    def _goto_viz_angles(self, angles: JointAngles, opening=None, target=None,
                         animate: bool = False, from_opening=None) -> None:
        """Move the arm to a pose without disturbing the chosen mode.

        A typed command calls this, and the user may still be part way through
        a sentence, so the mode radio and the joint-angle fields are left
        exactly as they are. The resulting pose is still reported numerically
        in the Remembered pose panel, which _apply_command refreshes.
        """
        if animate:
            self._start_animation(angles, opening, target, from_opening,
                                  start=self._angles)
        else:
            self._cancel_anim_job()
            self._draw(angles, opening, target)

    def close(self) -> None:
        """Shut down cleanly: drop in-flight work and stop every timer."""
        self.request_token += 1  # ignore any model answer still in flight
        self._closed = True
        pick_controller = getattr(self, "pick_controller", None)
        pick_job = (getattr(pick_controller, "after_job", None)
                    if pick_controller is not None else None)
        for job in (self._poll_job, self._anim_job,
                    getattr(self, "keyboard_job", None), pick_job):
            if job is not None:
                try:
                    self.root.after_cancel(job)
                except tk.TclError:
                    pass
        self._poll_job = self._anim_job = None
        self.keyboard_job = None
        if pick_controller is not None:
            pick_controller.after_job = None
            pick_controller.running = False
        self.keyboard_running = False
        self.keyboard_held.clear()
        if hasattr(self.keyboard, "clear_edges"):
            self.keyboard.clear_edges()
        while True:
            try:
                self.model_requests.get_nowait()
            except queue.Empty:
                break
        self.model_requests.put_nowait(None)
        self.root.destroy()


def _new_figure(size):
    from matplotlib.figure import Figure

    return Figure(figsize=size)


def _new_canvas(figure, master):
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    canvas = FigureCanvasTkAgg(figure, master=master)
    canvas.get_tk_widget().pack(fill="both", expand=True)
    return canvas


def _new_toolbar(canvas, master) -> None:
    # Matplotlib re-exports this at runtime, but Pyright only sees the private module.
    from matplotlib.backends._backend_tk import NavigationToolbar2Tk

    NavigationToolbar2Tk(canvas, master).update()


def main(config: ra.RobotConfig = CONFIG) -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")

    import matplotlib

    matplotlib.use("TkAgg")

    state = ensure_state_file()
    print(f"Dum-E ready. Model: {MODEL_PATH.name}")
    print(f"Remembered pose: {json.dumps(state, separators=(',', ':'))}")
    print("Type 'help' in the Command tab for what Dum-E understands.")

    root = tk.Tk()
    DumEApp(root, config=config)
    root.mainloop()


if __name__ == "__main__":
    main()
