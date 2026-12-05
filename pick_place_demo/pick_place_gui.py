"""Shared GUI pieces for the Dum-E ball pick-and-place demo.

The pure sequencing lives in :mod:`movements.pick_place`.  This module owns the
presentation details that used to be duplicated by the standalone demo: the 2D
reachability map, the fixed 3D view decorations, config-aware IK/FK adapters,
state writes, and the small controller that drives one ten-pose run.

Both ``Dum-E.py`` (as a mode) and ``pick_place_demo/ball_pick_place_demo.py``
(a thin launcher) build their own Tk widgets and hand them to
:class:`PickPlaceController`.  Nothing here creates a top-level window.
"""

from __future__ import annotations

import math
import random
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox
from typing import Any, Callable

from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from movements import pick_place as pp
from movements import robot_arm as ra
from gui.view_limits import GRID_STEP_MM

try:  # ``Dum-E.py`` puts mind/mind.py directly on sys.path.
    from mind import mind as brain  # type: ignore
except ImportError:  # standalone launchers import the mind package instead.
    import mind as brain  # type: ignore


# This module lives in pick_place_demo/, but state files belong to the project
# root.  Derive the root from the package directory so every launcher writes the
# same mind/robot_state.json and optional root mirror.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = PROJECT_ROOT / "mind" / "robot_state.json"
ROOT_STATE_FILE = PROJECT_ROOT / "robot_state.json"

HOME_STATE = brain.DEFAULT_STATE
HOME_ANGLES = ra.JointAngles(
    HOME_STATE["base"], HOME_STATE["joint1"], HOME_STATE["joint2"],
    HOME_STATE["joint3"], HOME_STATE["gripper_roll"],
)

ZONES = (pp.DROP_ZONE,)  # Only the green drop tray is a drawn region.
HOME_OPENING = pp.HOME_OPENING
RANDOM_INSET_MM = 5.0

# Use the same dense, eased interpolation as the main visualization.  The
# controller paces these samples by wall clock, so extra samples improve
# smoothness without changing the 16 ms tick cadence.
PICK_PLACE_FRAMES_PER_MOVE = ra.VIZ_ANIM_FRAMES
FAST_DWELL_FRAMES = 2
# Keep the original 0.2 s settle time when mirroring to hardware.
SERVO_DWELL_FRAMES = max(
    1, round(pp.SERVO_DWELL_S * 1000.0 / ra.VIZ_ANIM_FRAME_MS)
)

# The 2D map shows every XY point inside the arm's practical maximum reach.
# Its inner radius uses the largest ball plus the collision margin, so any
# point in the blue annulus stays safe for every random radius.
PICK_INNER_RADIUS_MM = pp.PICK_PLANE.min_radius_for(
    pp.BALL_RADIUS_MAX_MM, pp.COLLISION_MARGIN_MM
)
PICK_OUTER_RADIUS_MM = pp.PICK_PLANE.max_radius
PICK_OUTER_RADIUS_DOWN_MM = pp.PICK_PLANE_DOWN.max_radius
JOINT3_MODES = pp.JOINT3_MODES
MAP_LIMIT_MM = 1200.0

# Fixed, equal-mm limits keep the camera scale stable while the spawn point and
# random drop point change.  The simulation frame is deliberately wider than
# the reachable circle.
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
    """A small top-down map figure, without attaching it to a Tk widget."""
    figure = Figure(figsize=(2.7, 2.7), dpi=100)
    return figure, figure.add_subplot(111)


def new_map_canvas(figure: Figure, master: Any) -> Any:
    """Create a Tk canvas for ``figure`` without packing it."""
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    return FigureCanvasTkAgg(figure, master=master)


def normalize_joint3_mode(value: str) -> str:
    """Accept only the two UI approach modes; numeric angles stay in IK."""
    mode = str(value).strip().lower()
    if mode not in JOINT3_MODES:
        raise ValueError(
            f"Unknown J3 mode {value!r}; expected one of {', '.join(JOINT3_MODES)}."
        )
    return mode


def reach_radius_for(joint3_mode: str) -> float:
    """Outer spawn radius for the selected approach mode."""
    return pp.pick_plane_for(joint3_mode).max_radius


def is_reachable_spawn(
    x: float, y: float, pick_plane: pp.PickPlane | None = None
) -> bool:
    """Whether a 2D map click is a valid ball spawn coordinate."""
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
    """Paint the top-down reachability map; return the selected-point artist."""
    outer = PICK_OUTER_RADIUS_MM if outer_radius is None else float(outer_radius)
    ax.clear()
    ax.add_patch(Circle(
        (0.0, 0.0), outer,
        facecolor="#dbeafe", edgecolor="#2563eb", linewidth=1.5,
        alpha=0.75, zorder=0,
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
        linewidth=1.5, alpha=0.30, zorder=3,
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
    ticks = sorted({
        -outer,
        *(k * GRID_STEP_MM for k in range(-4, 5)),
        outer,
    })
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title("Reachable XY map")
    ax.text(
        0.0, outer + 25.0,
        f"{outer:.0f} mm reachable limit",
        ha="center", va="bottom", color="#1d4ed8", fontsize=7, zorder=7,
    )
    ax.annotate(
        f"{PICK_INNER_RADIUS_MM:.0f} mm clearance",
        xy=(PICK_INNER_RADIUS_MM, 0.0),
        xytext=(PICK_INNER_RADIUS_MM + 55.0, -65.0),
        ha="left", va="center", color="#4b5563", fontsize=6, zorder=7,
        arrowprops=dict(arrowstyle="-", color="#6b7280", linewidth=0.6),
    )
    return marker


def draw_3d_reach_boundary(ax, *, outer_radius: float | None = None):
    """Add a thin floor ring for the active approach mode's reach."""
    outer = PICK_OUTER_RADIUS_MM if outer_radius is None else float(outer_radius)
    angles = [index * 2.0 * math.pi / 128 for index in range(129)]
    line, = ax.plot(
        [outer * math.cos(angle) for angle in angles],
        [outer * math.sin(angle) for angle in angles],
        [0.0] * len(angles),
        color="#2563eb", linewidth=1.2, linestyle="--", alpha=0.85,
        label=f"{outer:.0f} mm reach boundary",
    )
    label = ax.text(
        outer, 0.0, 0.0,
        f"{outer:.0f} mm reach",
        color="#1d4ed8", fontsize=8,
    )
    return line, label


def draw_3d_simulation_frame(ax):
    """Mark the wider simulation area; this is not a selectable reach zone."""
    extent = SIM_FRAME_MM
    line, = ax.plot(
        [-extent, extent, extent, -extent, -extent],
        [-extent, -extent, extent, extent, -extent],
        [0.0] * 5,
        color="#6b7280", linewidth=1.0, linestyle=":", alpha=0.55,
        label="simulation frame",
    )
    label = ax.text(
        0.0, -extent, 0.0,
        f"view +/-{VIEW_3D_LIMIT_MM:.0f} mm",
        color="#4b5563", fontsize=8,
    )
    return line, label


def make_ik(config: ra.RobotConfig) -> pp.IK:
    """Limit-aware IK bound to ``config`` for one GUI instance."""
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
    """Grip-point FK bound to ``config`` for one GUI instance."""
    def grip_point(
        angles: ra.JointAngles, opening: float | None
    ) -> ra.CartesianPoint:
        return ra.forward_kinematics(
            angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
            config=config, opening=opening, gripper_roll=angles.joint4,
        )

    return grip_point


def write_pose(pose: dict[str, float], mirror_to_servo: bool) -> dict:
    """Persist a waypoint pose, optionally mirroring it for the servo bridge."""
    state = brain.save_pose_state(pose, STATE_FILE)
    if mirror_to_servo:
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
        mirror_var: Any,
        draw_pose: DrawPose,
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
        self.mirror_var = mirror_var
        self.draw_pose = draw_pose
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
        self.ball_radius = pp.BALL_RADIUS_MM

    @property
    def reach_radius(self) -> float:
        """Outer spawn radius for the selected J3 approach mode."""
        return self.pick_plane.max_radius

    def _animation_timing(self) -> tuple[int, int]:
        """Return ``(frames_per_move, dwell_frames)`` for the current run.

        Mirrored runs keep the servo settle time; simulation-only runs use a
        short dwell so each waypoint reads clearly and writes exactly once.
        """
        dwell = (
            SERVO_DWELL_FRAMES
            if bool(self.mirror_var.get())
            else FAST_DWELL_FRAMES
        )
        return PICK_PLACE_FRAMES_PER_MOVE, dwell

    # -- presentation ---------------------------------------------------
    def draw_map(self) -> None:
        draw_reachability_map(
            self.map_ax, self.spawn_xy, outer_radius=self.reach_radius
        )
        self.map_canvas.draw_idle()

    def draw_frame(self, frame: pp.Frame) -> None:
        # draw_pick_place can rebuild the axes when zones change; do it first.
        self.view.draw_pick_place(
            zones=ZONES, ball=frame.ball, ball_radius=frame.ball_radius
        )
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
        radius = self.ball_radius if ball_radius is None else float(ball_radius)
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
        self.spawn_point = ra.CartesianPoint(
            pick_xy[0], pick_xy[1], self.pick_plane.surface_z + radius
        )
        self.drop_point = ra.CartesianPoint(
            drop_xy[0], drop_xy[1], pp.DROP_ZONE.surface_z + radius
        )
        frames_per_move, dwell_frames = self._animation_timing()
        self.frames = pp.build_frames(
            waypoints, self.spawn_point, self.drop_point, self.fk,
            frames_per_move=frames_per_move, dwell_frames=dwell_frames,
            ball_radius=radius,
        )
        self.frame_index = 0
        self.run_btn.configure(state="normal")
        self.clear_btn.configure(state="normal")
        self.draw_frame(self.frames[0])
        self.draw_map()
        self.status.set(
            f"Spawn ({pick_xy[0]:.1f}, {pick_xy[1]:.1f}) / "
            f"drop ({drop_xy[0]:.1f}, {drop_xy[1]:.1f}) mm, "
            f"radius {radius:.1f} mm. "
            f"{len(waypoints)} poses ready - press Run sequence."
        )
        return True

    def preview_selected(self) -> bool:
        """Reroll the random drop/radius while keeping the picked point."""
        if self.spawn_xy is None:
            return False
        radius = pp.random_ball_radius(self.rng)
        drop_xy = pp.random_drop_point(
            pp.DROP_ZONE, rng=self.rng, inset=RANDOM_INSET_MM,
            ball_radius=radius, collision_margin=pp.COLLISION_MARGIN_MM,
        )
        return self.prepare(self.spawn_xy, drop_xy, ball_radius=radius)

    def set_joint3_mode(self, value: str) -> None:
        """Switch between free-wrist ``auto`` and strict ``down`` approach."""
        mode = normalize_joint3_mode(value)
        if mode == self.joint3_mode:
            return
        if self.running:
            self.stop("J3 mode changed; sequence stopped.")
        self.joint3_mode = mode
        self.pick_plane = pp.pick_plane_for(mode)
        if self.on_reach_change is not None:
            self.on_reach_change(mode, self.reach_radius)
        if self.spawn_xy is not None and not is_reachable_spawn(
            self.spawn_xy[0], self.spawn_xy[1], self.pick_plane
        ):
            self.reset()
            self.status.set(
                f"J3 {mode} reaches to {self.reach_radius:.0f} mm; "
                "pick a new point in the blue area."
            )
            return
        if self.spawn_xy is not None and self.drop_point is not None:
            self.prepare(
                self.spawn_xy,
                (self.drop_point.x, self.drop_point.y),
                ball_radius=self.ball_radius,
            )
        else:
            # on_reach_change may have cleared the 3D artists; rebuild Home.
            self.draw_pose(self.home_angles, HOME_OPENING)
            self.canvas.draw_idle()
            self.draw_map()

    def select_spawn_point(self, x: float, y: float) -> None:
        """Place the ball at an exact map coordinate and preview only."""
        if self.running:
            return
        if not is_reachable_spawn(x, y, self.pick_plane):
            self.status.set(
                "Pick inside the blue reachable area "
                f"({PICK_INNER_RADIUS_MM:.0f}-{self.reach_radius:.0f} mm "
                "from the origin)."
            )
            return
        self.spawn_xy = (float(x), float(y))
        if not self.preview_selected():
            self.reset()

    def on_map_click(self, event) -> None:
        if self.running:
            return
        if (event.inaxes is not self.map_ax
                or event.xdata is None or event.ydata is None):
            return
        self.select_spawn_point(float(event.xdata), float(event.ydata))

    def reset(self) -> None:
        """Remove the ball and disarm Run until a map point is picked."""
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
        self.ball_radius = pp.BALL_RADIUS_MM
        self.run_btn.configure(state="disabled")
        self.clear_btn.configure(state="disabled")
        self.status.set(DEFAULT_STATUS)
        self.view.draw_pick_place(
            zones=ZONES, ball=None, ball_radius=pp.BALL_RADIUS_MM
        )
        self.draw_pose(self.home_angles, HOME_OPENING)
        self.canvas.draw_idle()
        self.draw_map()

    # -- sequence -------------------------------------------------------
    def run(self) -> None:
        if self.spawn_xy is None or not self.frames or self.running:
            return
        # The picked coordinate persists.  Every run gets a fresh random drop
        # point and ball radius, even if a preview was just shown.
        if not self.preview_selected():
            return
        self.running = True
        self.frame_index = 0
        self.run_started_at = time.perf_counter()
        self.run_tick = 1
        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.clear_btn.configure(state="disabled")
        self.status.set("Running pick-and-place sequence...")
        self.tick()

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
        progress = (
            min(1.0, elapsed_ms / duration_ms) if duration_ms > 0 else 1.0
        )
        index = min(int(progress * (frame_count - 1)), frame_count - 1)

        self.draw_frame(self.frames[index])
        # Wall-clock pacing can skip displayed frames after a slow redraw. Walk
        # every crossed frame so each waypoint still writes exactly once.
        while self.frame_index <= index:
            frame = self.frames[self.frame_index]
            if frame.pose is not None:
                try:
                    state = write_pose(frame.pose, bool(self.mirror_var.get()))
                except (ValueError, OSError, RuntimeError) as exc:
                    self.stop(f"State write failed: {exc}")
                    return
                if self.on_state_write is not None:
                    self.on_state_write(state)
            self.frame_index += 1

        if index >= frame_count - 1:
            self.finish("Sequence complete. Ball resting in the drop zone.")
            return

        # Aim at the next absolute tick, not "N ms after this draw finished".
        # A slow redraw therefore skips a frame instead of stretching the run.
        self.run_tick = max(self.run_tick, index + 1)
        next_at = (
            self.run_started_at
            + self.run_tick * ra.VIZ_ANIM_FRAME_MS / 1000.0
        )
        delay_ms = max(0.0, (next_at - time.perf_counter()) * 1000.0)
        self.after_job = self.root.after(int(delay_ms), self.after_fired)

    def after_fired(self) -> None:
        self.after_job = None
        self.tick()

    def end_run(self, message: str, *, cancel_after: bool = False) -> None:
        """Shared teardown for completion, Stop, and state-write errors."""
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
        self.status.set(message)

    def finish(self, message: str) -> None:
        self.end_run(message)

    def stop(self, message: str | None = None) -> None:
        self.end_run(message or "Sequence stopped.", cancel_after=True)

    def close(self) -> None:
        self.stop("Closed.")

