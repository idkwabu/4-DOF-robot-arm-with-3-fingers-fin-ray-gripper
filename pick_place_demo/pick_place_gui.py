"""Shared GUI pieces for the Dum-E ball pick-and-place demo.

The pure sequencing lives in :mod:`movements.pick_place`.  This module owns the
presentation details: 2D reachability map, fixed 3D view decorations, config-
aware IK/FK adapters, state/bridge writes, and the controller that drives one
ten-pose run.

Both ``Dum-E.py`` and ``pick_place_demo/ball_pick_place_demo.py`` hand their own
Tk widgets to :class:`PickPlaceController`.  Nothing here creates a top-level
window.
"""

from __future__ import annotations

import math
import random
import time
import uuid
import tkinter as tk
from pathlib import Path
from tkinter import messagebox
from typing import Any, Callable

from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from movements import pick_place as pp
from movements import robot_arm as ra

def pose_from_angles(angles: ra.JointAngles, opening: float) -> dict[str, float]:
    return {
        "base": float(angles.theta_base),
        "joint1": float(angles.joint1),
        "joint2": float(angles.joint2),
        "joint3": float(angles.joint3),
        "gripper_roll": float(angles.joint4),
        "gripper": max(0.0, min(1.0, float(opening) / 100.0)),
    }

from gui.view_limits import GRID_STEP_MM

try:  # ``Dum-E.py`` puts mind/mind.py directly on sys.path.
    from mind import mind as brain  # type: ignore
except ImportError:  # standalone launchers import the mind package instead.
    import mind as brain  # type: ignore

# State files belong to the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = PROJECT_ROOT / "mind" / "robot_state.json"
ROOT_STATE_FILE = PROJECT_ROOT / "robot_state.json"

try:
    from core.simulation_bridge import BRIDGE_FILE as SIM_BRIDGE_FILE
    from core.simulation_bridge import PROTOCOL_VERSION as SIM_PROTOCOL_VERSION
    from core.simulation_bridge import publish_message as publish_sim_message
except Exception:  # optional dependency for non-sim launch contexts
    SIM_BRIDGE_FILE = PROJECT_ROOT / "simulation_bridge.json"
    SIM_PROTOCOL_VERSION = 1
    publish_sim_message = None

HOME_STATE = brain.DEFAULT_STATE
HOME_ANGLES = ra.JointAngles(
    HOME_STATE["base"], HOME_STATE["joint1"], HOME_STATE["joint2"],
    HOME_STATE["joint3"], HOME_STATE["gripper_roll"],
)

ZONES = (pp.DROP_ZONE,)  # Only the green drop tray is a drawn region.
HOME_OPENING = pp.HOME_OPENING
RANDOM_INSET_MM = 5.0

# Match main visualization density/easing. Wall-clock pacing keeps animation
# smooth; waypoint writes happen only on pose frames.
PICK_PLACE_FRAMES_PER_MOVE = ra.VIZ_ANIM_FRAMES
FAST_DWELL_FRAMES = 2
MOTOR_DWELL_FRAMES = int(
    round(pp.MOTOR_DWELL_S * 1000.0 / ra.VIZ_ANIM_FRAME_MS)
)

PICK_INNER_RADIUS_MM = pp.PICK_PLANE.min_radius_for(
    pp.BALL_RADIUS_MAX_MM, pp.COLLISION_MARGIN_MM
)
PICK_OUTER_RADIUS_MM = pp.PICK_PLANE.max_radius
PICK_OUTER_RADIUS_DOWN_MM = pp.PICK_PLANE_DOWN.max_radius
JOINT3_MODES = pp.JOINT3_MODES
MAP_LIMIT_MM = 1200.0

VIEW_3D_LIMIT_MM = 1200.0
SIM_FRAME_MM = 1100.0
VIEW_3D_Z_MIN_MM = -150.0
VIEW_3D_Z_MAX_MM = 700.0
VIEW_3D_LIMITS = (
    (-VIEW_3D_LIMIT_MM, VIEW_3D_LIMIT_MM),
    (-VIEW_3D_LIMIT_MM, VIEW_3D_LIMIT_MM),
    (VIEW_3D_Z_MIN_MM, VIEW_3D_Z_MAX_MM),
)

DEFAULT_STATUS = (
    "Click any point in the blue reachable area to place "
    "the ball, then press Run sequence."
)

DrawPose = Callable[[ra.JointAngles, float | None], None]


def make_map_figure() -> tuple[Figure, Any]:
    figure = Figure(figsize=(2.7, 2.7), dpi=100)
    return figure, figure.add_subplot(111)


def new_map_canvas(figure: Figure, master: Any) -> Any:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    return FigureCanvasTkAgg(figure, master=master)


def normalize_joint3_mode(value: str) -> str:
    mode = str(value).strip().lower()
    if mode not in JOINT3_MODES:
        raise ValueError(
            f"Unknown J3 mode {value!r}; expected one of {', '.join(JOINT3_MODES)}."
        )
    return mode


def reach_radius_for(joint3_mode: str) -> float:
    return pp.pick_plane_for(joint3_mode).max_radius


def is_reachable_spawn(
    x: float, y: float, pick_plane: pp.PickPlane | None = None
) -> bool:
    plane = pp.PICK_PLANE if pick_plane is None else pick_plane
    return plane.contains(
        float(x), float(y), pp.BALL_RADIUS_MAX_MM, pp.COLLISION_MARGIN_MM
    )


def draw_reachability_map(
    ax,
    selected: tuple[float, float] | None = None,
    *,
    outer_radius: float | None = None,
):
    outer = PICK_OUTER_RADIUS_MM if outer_radius is None else float(outer_radius)
    ax.clear()
    ax.add_patch(Circle(
        (0.0, 0.0), outer,
        facecolor="#dbeafe", edgecolor="#2563eb", linewidth=1.5,
        alpha=1.0, zorder=0,
    ))
    ax.add_patch(Circle(
        (0.0, 0.0), PICK_INNER_RADIUS_MM,
        facecolor="#e5e7db", edgecolor="#6b7280", linewidth=1.2,
        linestyle="--", zorder=1,
    ))
    ax.add_patch(Circle(
        (0.0, 0.0), ra.BASE_RADIUS_MM,
        facecolor="dimgray", edgecolor="black", linewidth=0.8, zorder=2,
    ))
    ax.add_patch(Rectangle(
        (pp.DROP_ZONE.center_x - pp.DROP_ZONE.half_x,
         pp.DROP_ZONE.center_y - pp.DROP_ZONE.half_y),
        2.0 * pp.DROP_ZONE.half_x, 2.0 * pp.DROP_ZONE.half_y,
        facecolor=pp.DROP_ZONE.color, edgecolor=pp.DROP_ZONE.color,
        linewidth=1.5, alpha=1.0, zorder=3,
    ))
    for value in (k * GRID_STEP_MM for k in range(-4, 5)):
        ax.axvline(value, color="gray", linewidth=0.5, alpha=0.25, zorder=4)
        ax.axhline(value, color="gray", linewidth=0.5, alpha=0.25, zorder=4)
    ax.plot(0.0, 0.0, marker="o", color="black", markersize=3, zorder=5)

    marker = None
    if selected is not None:
        x, y = selected
        marker, = ax.plot(
            [x], [y], linestyle="None", marker="o", markersize=7,
            markerfacecolor="tab:red", markeredgecolor="white",
            markeredgewidth=0.8, zorder=6,
        )

    ax.set_xlim(-MAP_LIMIT_MM, MAP_LIMIT_MM)
    ax.set_ylim(-MAP_LIMIT_MM, MAP_LIMIT_MM)
    ax.set_aspect("equal", adjustable="box")
    ticks = sorted({-outer, *(k * GRID_STEP_MM for k in range(-4, 5)), outer})
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title("Reachable XY map")
    ax.text(0.0, outer + 25.0, f"{outer:.0f} mm reachable limit",
            ha="center", va="bottom", color="#1d4ed8", fontsize=7, zorder=7)
    ax.annotate(
        f"{PICK_INNER_RADIUS_MM:.0f} mm clearance",
        xy=(PICK_INNER_RADIUS_MM, 0.0),
        xytext=(PICK_INNER_RADIUS_MM + 55.0, -65.0),
        ha="left", va="center", color="#4b5563", fontsize=6, zorder=7,
        arrowprops=dict(arrowstyle="-", color="#6b7280", linewidth=0.6),
    )
    return marker


def draw_3d_reach_boundary(ax, *, outer_radius: float | None = None):
    outer = PICK_OUTER_RADIUS_MM if outer_radius is None else float(outer_radius)
    angles = [index * 2.0 * math.pi / 128 for index in range(129)]
    line, = ax.plot(
        [outer * math.cos(angle) for angle in angles],
        [outer * math.sin(angle) for angle in angles],
        [0.0] * len(angles),
        color="#2563eb", linewidth=1.2, linestyle="--", alpha=1.0,
        label=f"{outer:.0f} mm reach boundary",
    )
    label = ax.text(outer, 0.0, 0.0, f"{outer:.0f} mm reach", color="#1d4ed8", fontsize=8)
    return line, label


def draw_3d_simulation_frame(ax):
    extent = SIM_FRAME_MM
    line, = ax.plot(
        [-extent, extent, extent, -extent, -extent],
        [-extent, -extent, extent, extent, -extent],
        [0.0] * 5,
        color="#6b7280", linewidth=1.0, linestyle=":", alpha=1.0,
        label="simulation frame",
    )
    label = ax.text(0.0, -extent, 0.0, f"view +/-{VIEW_3D_LIMIT_MM:.0f} mm", color="#4b5563", fontsize=8)
    return line, label


def make_ik(config: ra.RobotConfig) -> pp.IK:
    def solve(
        x: float, y: float, z: float,
        *,
        joint2_up: bool = True,
        joint3: float | str = "auto",
        opening: float | None = 0.0,
        gripper_roll: float = 0.0,
    ) -> ra.JointAngles:
        return ra.solve_ik_limited(
            x, y, z,
            config=config, joint2_up=joint2_up, joint3=joint3,
            opening=opening, gripper_roll=gripper_roll,
        )
    return solve


def make_fk(config: ra.RobotConfig) -> pp.FK:
    def grip_point(angles: ra.JointAngles, opening: float | None) -> ra.CartesianPoint:
        return ra.forward_kinematics(
            angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
            config=config, opening=opening, gripper_roll=angles.joint4,
        )
    return grip_point


def publish_sim_event(message: dict[str, Any]) -> None:
    if publish_sim_message is None:
        return
    try:
        publish_sim_message(message, SIM_BRIDGE_FILE)
    except Exception:
        # Simulation bridge must never break GUI/motor control.
        pass


def write_pose_state(pose: dict[str, float], mirror_to_motors: bool) -> dict[str, float]:
    """Persist waypoint pose for hardware mirroring (and GUI state)."""
    state = brain.save_pose_state(pose, STATE_FILE)
    if mirror_to_motors:
        brain._write_json(ROOT_STATE_FILE, state)
    return state


class PickPlaceController:
    """State machine shared by the standalone demo and the main Dum-E mode."""

    def __init__(
        self,
        *,
        root: Any,
        config: ra.RobotConfig,
        view: Any,
        canvas: Any,
        map_ax: Any,
        map_canvas: Any,
        run_btn: Any,
        stop_btn: Any,
        clear_btn: Any,
        status: Any,
        draw_pose: DrawPose,
        mirror_var: Any = None,
        on_state_write: Callable[[dict[str, float]], None] | None = None,
        home_angles: ra.JointAngles | None = None,
        joint3_mode: str = "auto",
        on_reach_change: Callable[[str, float], None] | None = None,
    ) -> None:
        self.root = root
        self.cfg = config
        self.view = view
        self.canvas = canvas
        self.map_ax = map_ax
        self.map_canvas = map_canvas
        self.run_btn = run_btn
        self.stop_btn = stop_btn
        self.clear_btn = clear_btn
        self.status = status
        self.draw_pose = draw_pose
        self.mirror_var = mirror_var
        self.on_state_write = on_state_write
        self.home_angles = HOME_ANGLES if home_angles is None else home_angles
        self.joint3_mode = normalize_joint3_mode(joint3_mode)
        self.pick_plane = pp.pick_plane_for(self.joint3_mode)
        self.on_reach_change = on_reach_change

        self.ik = make_ik(config)
        self.fk = make_fk(config)
        self.rng = random.Random()
        self.running = False
        self.after_job: str | None = None
        self.run_started_at: float | None = None
        self.run_tick = 0
        self.frames: tuple[pp.Frame, ...] = ()
        self.waypoints: tuple[pp.Waypoint, ...] = ()
        self.frame_index = 0
        self.spawn_xy: tuple[float, float] | None = None
        self.spawn_point: ra.CartesianPoint | None = None
        self.drop_point: ra.CartesianPoint | None = None
        self._session_ball_radius = pp.random_ball_radius(self.rng)
        self.ball_radius = self._session_ball_radius
        self.bridge_sequence_id: str | None = None
        self.bridge_event_id = 0
        self.bridge_waypoint_index = 0
        self.last_bridge_message: dict[str, Any] | None = None
        self._bridge_last_pose: dict[str, float] | None = None
        self._bridge_last_t = 0.0
        self._state_last_pose: dict[str, float] | None = None
        self._state_last_t = 0.0

    @property
    def reach_radius(self) -> float:
        return self.pick_plane.max_radius

    def _mirror_enabled(self) -> bool:
        # Default to mirroring when no UI toggle is provided (root Dum-E.py).
        return bool(self.mirror_var.get()) if self.mirror_var is not None else True

    def _animation_timing(self) -> tuple[int, int]:
        """Pause longer per waypoint when hardware mirroring is enabled."""
        dwell_frames = MOTOR_DWELL_FRAMES if self._mirror_enabled() else FAST_DWELL_FRAMES
        return PICK_PLACE_FRAMES_PER_MOVE, dwell_frames

    def publish_session_ready(self) -> None:
        """Publish startup pose/scene so sim_dume.m can start before first run."""
        radius = float(self._session_ball_radius)
        spawn_center = [200.0, 0.0, float(self.pick_plane.surface_z + radius)]
        drop_center = [
            float(pp.DROP_ZONE.center_x),
            float(pp.DROP_ZONE.center_y),
            float(pp.DROP_ZONE.surface_z + radius),
        ]
        self.bridge_sequence_id = uuid.uuid4().hex
        self.bridge_event_id = 1
        message = {
            "protocol_version": SIM_PROTOCOL_VERSION,
            "sequence_id": self.bridge_sequence_id,
            "event_id": 1,
            "event_type": "session_ready",
            "timestamp_unix": time.time(),
            "waypoint": {"index": 0, "name": "Session ready", "ball_phase": "pick"},
            "sequence_duration_s": 0.0,
            "pose_deg": dict(HOME_STATE),
            "scene": {
                "coordinate_frame": "gui_world_xyz_up",
                "units": "mm",
                "ball": {
                    "radius_mm": radius,
                    "spawn_center_mm": spawn_center,
                    "center_mm": spawn_center,
                    "phase": "pick",
                },
                "destination": {
                    "ball_center_mm": drop_center,
                    "zone_center_xy_mm": [float(pp.DROP_ZONE.center_x), float(pp.DROP_ZONE.center_y)],
                    "surface_z_mm": float(pp.DROP_ZONE.surface_z),
                    "size_mm": [float(2 * pp.DROP_ZONE.half_x), float(2 * pp.DROP_ZONE.half_y)],
                    "rim_height_mm": float(pp.DROP_ZONE.rim_height),
                },
            },
        }
        publish_sim_event(message)
        self.last_bridge_message = message

    def _bridge_message(
        self,
        event_type: str,
        pose: dict[str, float],
        frame: pp.Frame,
        waypoint: pp.Waypoint,
        *,
        event_id: int | None = None,
    ) -> dict[str, Any]:
        if self.bridge_sequence_id is None:
            self.bridge_sequence_id = uuid.uuid4().hex
        if self.spawn_point is None or self.drop_point is None:
            raise RuntimeError("Pick/place scene is missing spawn or destination data.")
        ball = frame.ball
        spawn_center = self.spawn_point
        drop_center = self.drop_point
        # For bridge/scene, prefer physical ball centers (not seated grip targets).
        if waypoint.ball_center is not None:
            if waypoint.ball_phase == pp.BALL_AT_DROP:
                drop_center = waypoint.ball_center
            elif waypoint.ball_phase in (pp.BALL_AT_PICK, pp.BALL_ATTACHED):
                spawn_center = waypoint.ball_center
        return {
            "protocol_version": SIM_PROTOCOL_VERSION,
            "sequence_id": self.bridge_sequence_id,
            "event_id": (self.bridge_event_id + 1) if event_id is None else int(event_id),
            "event_type": event_type,
            "timestamp_unix": time.time(),
            "waypoint": {
                "index": self.bridge_waypoint_index,
                "name": waypoint.name,
                "ball_phase": waypoint.ball_phase,
            },
            "sequence_duration_s": max(0, len(self.frames) - 1) * ra.VIZ_ANIM_FRAME_MS / 1000.0,
            "pose_deg": dict(pose),
            "scene": {
                "coordinate_frame": "gui_world_xyz_up",
                "units": "mm",
                "ball": {
                    "radius_mm": float(self.ball_radius),
                    "spawn_center_mm": [float(spawn_center.x), float(spawn_center.y), float(spawn_center.z)],
                    "center_mm": [float(ball.x), float(ball.y), float(ball.z)],
                    "phase": waypoint.ball_phase,
                },
                "destination": {
                    "ball_center_mm": [float(drop_center.x), float(drop_center.y), float(drop_center.z)],
                    "zone_center_xy_mm": [float(pp.DROP_ZONE.center_x), float(pp.DROP_ZONE.center_y)],
                    "surface_z_mm": float(pp.DROP_ZONE.surface_z),
                    "size_mm": [float(2 * pp.DROP_ZONE.half_x), float(2 * pp.DROP_ZONE.half_y)],
                    "rim_height_mm": float(pp.DROP_ZONE.rim_height),
                },
            },
        }

    # -- presentation ---------------------------------------------------
    def draw_map(self) -> None:
        draw_reachability_map(self.map_ax, self.spawn_xy, outer_radius=self.reach_radius)
        self.map_canvas.draw_idle()

    def draw_frame(self, frame: pp.Frame) -> None:
        self.view.draw_pick_place(zones=ZONES, ball=frame.ball, ball_radius=frame.ball_radius)
        self.draw_pose(frame.angles, frame.opening)
        self.canvas.draw_idle()

    # -- selection ------------------------------------------------------
    def prepare(
        self,
        pick_xy: tuple[float, float],
        drop_xy: tuple[float, float],
        *,
        ball_radius: float | None = None,
    ) -> bool:
        """Build and preview a sequence for one picked spawn/drop pair."""
        radius = self._session_ball_radius if ball_radius is None else float(ball_radius)
        self.ball_radius = radius
        try:
            waypoints = pp.build_sequence(
                pick_xy, drop_xy,
                ik=self.ik, home_angles=self.home_angles,
                ball_radius=radius, config=self.cfg,
                joint3=self.joint3_mode, pick_zone=self.pick_plane,
            )
        except ValueError as exc:
            messagebox.showerror("DUM-E", str(exc))
            return False

        self.spawn_xy = (float(pick_xy[0]), float(pick_xy[1]))
        self.waypoints = waypoints
        self.spawn_point = ra.CartesianPoint(pick_xy[0], pick_xy[1], self.pick_plane.surface_z + radius)
        self.drop_point = ra.CartesianPoint(drop_xy[0], drop_xy[1], pp.DROP_ZONE.surface_z + radius)
        frames_per_move, dwell_frames = self._animation_timing()
        self.frames = pp.build_frames(
            waypoints, self.spawn_point, self.drop_point, self.fk,
            frames_per_move=frames_per_move, dwell_frames=dwell_frames,
            ball_radius=radius, config=self.cfg,
        )
        self.frame_index = 0
        self.run_btn.configure(state="normal")
        self.clear_btn.configure(state="normal")
        self.draw_frame(self.frames[0])
        self.draw_map()
        self.status.set(
            f"Spawn ({pick_xy[0]:.1f}, {pick_xy[1]:.1f}) / "
            f"drop ({drop_xy[0]:.1f}, {drop_xy[1]:.1f}) mm, "
            f"radius {radius:.1f} mm. {len(waypoints)} poses ready - press Run sequence."
        )
        return True

    def preview_selected(self) -> bool:
        """Reroll the random drop while keeping the picked point and session radius."""
        if self.spawn_xy is None:
            return False
        drop_xy = pp.random_drop_point(
            pp.DROP_ZONE, rng=self.rng, inset=RANDOM_INSET_MM,
            ball_radius=self._session_ball_radius, collision_margin=pp.COLLISION_MARGIN_MM,
        )
        return self.prepare(self.spawn_xy, drop_xy, ball_radius=self._session_ball_radius)

    def set_joint3_mode(self, value: str) -> None:
        mode = normalize_joint3_mode(value)
        if mode == self.joint3_mode:
            return
        if self.running:
            self.stop("J3 mode changed; sequence stopped.")
        self.joint3_mode = mode
        self.pick_plane = pp.pick_plane_for(mode)
        if self.on_reach_change is not None:
            self.on_reach_change(mode, self.reach_radius)
        if self.spawn_xy is not None and not is_reachable_spawn(self.spawn_xy[0], self.spawn_xy[1], self.pick_plane):
            self.reset()
            self.status.set(
                f"J3 {mode} reaches to {self.reach_radius:.0f} mm; pick a new point in the blue area."
            )
            return
        if self.spawn_xy is not None and self.drop_point is not None:
            self.prepare(self.spawn_xy, (self.drop_point.x, self.drop_point.y), ball_radius=self._session_ball_radius)
        else:
            self.draw_pose(self.home_angles, HOME_OPENING)
            self.canvas.draw_idle()
            self.draw_map()

    def select_spawn_point(self, x: float, y: float) -> None:
        if self.running:
            return
        if not is_reachable_spawn(x, y, self.pick_plane):
            self.status.set(
                "Pick inside the blue reachable area "
                f"({PICK_INNER_RADIUS_MM:.0f}-{self.reach_radius:.0f} mm from the origin)."
            )
            return
        self.spawn_xy = (float(x), float(y))
        if not self.preview_selected():
            self.reset()

    def on_map_click(self, event) -> None:
        if self.running:
            return
        if event.inaxes is not self.map_ax or event.xdata is None or event.ydata is None:
            return
        self.select_spawn_point(float(event.xdata), float(event.ydata))

    def reset(self) -> None:
        if self.running:
            self.stop("Selection cleared.")
        self.spawn_xy = None
        self.waypoints = ()
        self.spawn_point = None
        self.drop_point = None
        self.frames = ()
        self.frame_index = 0
        self.run_started_at = None
        self.run_tick = 0
        self.ball_radius = self._session_ball_radius
        self.run_btn.configure(state="disabled")
        self.clear_btn.configure(state="disabled")
        self.status.set(DEFAULT_STATUS)
        self.view.draw_pick_place(zones=ZONES, ball=None, ball_radius=self._session_ball_radius)
        self.draw_pose(self.home_angles, HOME_OPENING)
        self.canvas.draw_idle()
        self.draw_map()


    # -- sequence -------------------------------------------------------
    def run(self) -> None:
        if self.spawn_xy is None or not self.frames or self.running:
            return
        # Keep spawn point + session radius; reroll drop for each run.
        if not self.preview_selected():
            return
        self.running = True
        self.frame_index = 0
        self.run_started_at = time.perf_counter()
        self.run_tick = 1
        self.bridge_sequence_id = uuid.uuid4().hex
        self.bridge_event_id = 0
        self.bridge_waypoint_index = 0
        self.last_bridge_message = None
        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.clear_btn.configure(state="disabled")
        self.status.set("Running pick-and-place sequence...")
        try:
            first = self.frames[0]
            if self.waypoints:
                msg = self._bridge_message("sequence_started", self.waypoints[0].pose, first, self.waypoints[0])
                publish_sim_event(msg)
                self.bridge_event_id = msg["event_id"]
                self.last_bridge_message = msg
        except Exception:
            pass
        self.tick()

    def _current_waypoint(self) -> pp.Waypoint | None:
        if not self.waypoints:
            return None
        wi = min(max(self.bridge_waypoint_index, 0), len(self.waypoints) - 1)
        return self.waypoints[wi]

    def _should_stream(self, now: float, last_t: float, pose: dict[str, float], last_pose: dict[str, float] | None) -> bool:
        if (now - last_t) < (1.0 / 30.0):
            return False
        if last_pose is None:
            return True
        return any(abs(float(pose[k]) - float(last_pose.get(k, 0.0))) > 1e-4 for k in pose)

    def _publish_frame_sample(self, frame: pp.Frame, *, force: bool = False) -> None:
        """Continuously publish pose samples for Simscape/GUI followers."""
        if publish_sim_message is None or self.bridge_sequence_id is None:
            return
        waypoint = self._current_waypoint()
        if waypoint is None:
            return
        pose = pose_from_angles(frame.angles, frame.opening)
        now = time.perf_counter()
        if not force and not self._should_stream(now, self._bridge_last_t, pose, self._bridge_last_pose):
            return
        self.bridge_event_id += 1
        msg = self._bridge_message("pose", pose, frame, waypoint, event_id=self.bridge_event_id)
        publish_sim_event(msg)
        self.last_bridge_message = msg
        self._bridge_last_pose = dict(pose)
        self._bridge_last_t = now

    def _write_frame_state(self, frame: pp.Frame, *, force: bool = False) -> None:
        pose = pose_from_angles(frame.angles, frame.opening)
        now = time.perf_counter()
        mirror = self._mirror_enabled()
        # Always keep mind state fresh during motion; mirror root only when enabled.
        if not force and not self._should_stream(now, self._state_last_t, pose, self._state_last_pose):
            return
        try:
            state = brain.save_pose_state(pose, STATE_FILE, ROOT_STATE_FILE if mirror else None)
            self._state_last_pose = dict(pose)
            self._state_last_t = now
            if self.on_state_write is not None:
                self.on_state_write(state)
        except (ValueError, OSError, RuntimeError) as exc:
            self.stop(f"State write failed: {exc}")

    def _publish_waypoint(self, frame: pp.Frame) -> None:
        """Publish a waypoint boundary event (state/mirror handled per-frame)."""
        if frame.pose is None or not self.waypoints:
            return
        wi = self.bridge_waypoint_index
        if wi < 0 or wi >= len(self.waypoints):
            return
        try:
            self.bridge_event_id += 1
            msg = self._bridge_message("waypoint", frame.pose, frame, self.waypoints[wi], event_id=self.bridge_event_id)
            publish_sim_event(msg)
            self.last_bridge_message = msg
            self._bridge_last_pose = dict(frame.pose)
            self._bridge_last_t = time.perf_counter()
        except Exception as exc:
            self.stop(f"Bridge publish failed: {exc}")
            return
        # Force final state write on waypoint boundaries.
        self._write_frame_state(frame, force=True)
        if not self.running:
            return
        self.bridge_waypoint_index = wi + 1

    def tick(self) -> None:
        if not self.running:
            return
        frame_count = len(self.frames)
        if self.frame_index >= frame_count:
            self.finish("Sequence complete. Ball resting in the drop zone.")
            return
        if self.run_started_at is None:
            self.run_started_at = time.perf_counter()
        now = time.perf_counter()
        duration_ms = (frame_count - 1) * ra.VIZ_ANIM_FRAME_MS
        elapsed_ms = max(0.0, (now - self.run_started_at) * 1000.0)
        progress = min(1.0, elapsed_ms / duration_ms) if duration_ms > 0 else 1.0
        index = min(int(progress * (frame_count - 1)), frame_count - 1)

        self.draw_frame(self.frames[index])

        frame = self.frames[index]
        # Continuous bridge/state stream for every interpolated frame (30 Hz cap).
        self._publish_frame_sample(frame, force=(index >= frame_count - 1))
        self._write_frame_state(frame, force=(index >= frame_count - 1))
        if not self.running:
            return

        # Walk crossed frames so waypoint boundary events are never skipped.
        while self.frame_index <= index:
            crossed = self.frames[self.frame_index]
            if crossed.pose is not None and self.running:
                self._publish_waypoint(crossed)
                if not self.running:
                    return
            self.frame_index += 1

        if index >= frame_count - 1:
            self.finish("Sequence complete. Ball resting in the drop zone.")
            return

        # Aim at next absolute tick to avoid slowdown accumulation.
        self.run_tick = max(self.run_tick, index + 1)
        next_at = self.run_started_at + self.run_tick * ra.VIZ_ANIM_FRAME_MS / 1000.0
        delay_ms = max(0.0, (next_at - time.perf_counter()) * 1000.0)
        self.after_job = self.root.after(int(delay_ms), self.after_fired)

    def after_fired(self) -> None:
        self.after_job = None
        self.tick()

    def end_run(self, message: str, *, cancel_after: bool = False) -> None:
        """Shared teardown for completion, Stop, and write/publish errors."""
        bridge_error = None
        if self.running and self.last_bridge_message is not None and publish_sim_message is not None:
            try:
                terminal = dict(self.last_bridge_message)
                self.bridge_event_id += 1
                terminal.update(
                    event_id=self.bridge_event_id,
                    event_type=("sequence_completed" if message.startswith("Sequence complete") else "sequence_stopped"),
                    timestamp_unix=time.time(),
                )
                publish_sim_event(terminal)
                self.last_bridge_message = terminal
            except Exception as exc:
                bridge_error = exc

        self.running = False
        self.run_started_at = None
        self.run_tick = 0
        if cancel_after and self.after_job is not None:
            try:
                self.root.after_cancel(self.after_job)
            except tk.TclError:
                pass
            self.after_job = None
        ready = "normal" if self.spawn_xy is not None else "disabled"
        self.run_btn.configure(state=ready)
        self.stop_btn.configure(state="disabled")
        self.clear_btn.configure(state=ready)
        if bridge_error is not None:
            message = f"{message} (simulation bridge: {bridge_error})"
        self.status.set(message)

    def finish(self, message: str) -> None:
        self.end_run(message)

    def stop(self, message: str | None = None) -> None:
        self.end_run(message or "Sequence stopped.", cancel_after=True)

    def close(self) -> None:
        self.stop("Closed.")
