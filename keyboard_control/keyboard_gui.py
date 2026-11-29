"""Tkinter simulator for keyboard-controlled DUM-E poses.

This window embeds the same ``movements.robot_arm.RobotView`` renderer used by
``movements/robot_arm_gui.py``. It drives the shared ``KeyboardController`` from
focused Tk key events, writes the same ``robot_state.json`` values as the CLI,
and visualizes every pose change in 3D.

Run it with:

    python keyboard_control/keyboard_gui.py
"""

from __future__ import annotations

import sys
import time
import tkinter as tk
from itertools import product
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Dict, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
MOVEMENTS_DIR = REPO_ROOT / "movements"
for _path in (REPO_ROOT, MOVEMENTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import keyboard_control as kc  # noqa: E402
import robot_arm as ra  # noqa: E402
from view_limits import (  # noqa: E402
    ZOOM_IN_FACTOR,
    ZOOM_OUT_FACTOR,
    origin_centered_limits,
    span,
    zoom_limits,
    zoom_within_bounds,
)

# Re-export the Tk-facing helpers from the shared library. Existing callers and
# tests can keep importing them from this module.
KEY_ALIASES = kc.KEY_ALIASES
SCROLL_KEYS = kc.SCROLL_KEYS
normalize_keysym = kc.normalize_keysym


def state_to_angles(state: Mapping[str, float]) -> ra.JointAngles:
    """Turn the six state values into the renderer's ``JointAngles``."""
    return ra.JointAngles(
        theta_base=float(state["base"]),
        joint1=float(state["joint1"]),
        joint2=float(state["joint2"]),
        joint3=float(state["joint3"]),
        joint4=float(state["gripper_roll"]),
    )


def workspace_view_limits(
    config: ra.RobotConfig = ra.DEFAULT_CONFIG,
    startup_pose: Optional[Mapping[str, float]] = None,
    padding: float = 1.05,
) -> tuple[tuple[float, float], ...]:
    """Return one fixed view box that encloses the reachable workspace.

    ``RobotView`` only redraws its grid and applies axis limits when the limits
    change. Sampling the joint limits once at startup lets every later draw use
    the same box, so the environment stays still while the arm moves.
    """
    if padding <= 0:
        raise ValueError("padding must be greater than zero")
    joint_limits = config.joint_limits

    def samples(joint: str) -> tuple[float, float, float]:
        low, high = (float(value) for value in joint_limits[joint])
        middle = 0.0 if low <= 0.0 <= high else (low + high) / 2.0
        return low, middle, high

    poses = []
    openings = []
    combinations = product(
        samples("base"),
        samples("joint1"),
        samples("joint2"),
        samples("joint3"),
        samples("gripper_roll"),
    )
    for base, joint1, joint2, joint3, roll in combinations:
        pose = ra.JointAngles(base, joint1, joint2, joint3, roll)
        for opening in (0.0, 1.0):
            poses.append(pose)
            openings.append(opening)

    if startup_pose is not None:
        poses.append(state_to_angles(startup_pose))
        openings.append(float(startup_pose.get("gripper", config.gripper_opening)))

    box = ra.animation_limits(poses, config, openings, None)
    return zoom_limits(origin_centered_limits(box), padding)


def _load_tk_matplotlib():
    """Initialise the Tk backend lazily so pure tests need no display."""
    import matplotlib

    matplotlib.use("TkAgg")  # select the backend before importing its canvas
    from matplotlib.backends._backend_tk import NavigationToolbar2Tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d)

    return Figure, FigureCanvasTkAgg, NavigationToolbar2Tk


HeldKeyReader = kc.HeldKeyReader


class KeyboardSimulator:
    """Tk window that jogs state and renders the resulting arm pose."""

    def __init__(self, root: tk.Tk, settings: kc.Settings) -> None:
        self.root = root
        self.settings = settings
        self.config = ra.DEFAULT_CONFIG
        self.held: set[str] = set()
        self.status_var = tk.StringVar(value="Ready")
        self.mode_var = tk.StringVar(value="RUNNING")
        self.active_var = tk.StringVar(value="-")
        self.dry_var = tk.BooleanVar(value=settings.dry_run)
        self.pose_vars: Dict[str, tk.StringVar] = {}

        self.controller = kc.KeyboardController(
            settings, HeldKeyReader(self.held), printer=self._log
        )
        # Opening the simulator must not blindly overwrite a remembered pose.
        self.controller.last_written = dict(self.controller.startup_pose)
        self.view_limits = workspace_view_limits(
            self.config, self.controller.startup_pose
        )
        self.base_limits = self.view_limits

        self.running = True
        self.after_id: Optional[str] = None
        self.last_tick = time.perf_counter()
        self.run_button: Optional[ttk.Button] = None
        self.view: Optional[ra.RobotView] = None
        self.canvas = None

        self._build_ui()
        self._bind_keys()
        self._refresh()
        self._schedule()

    def _log(self, message: str) -> None:
        self.status_var.set(message.strip())

    def _build_ui(self) -> None:
        self.root.title("DUM-E keyboard simulator")
        self.root.geometry("1120x660")
        self.root.minsize(900, 520)

        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)

        header = ttk.Frame(main)
        header.pack(fill="x")
        self.run_button = ttk.Button(
            header, text="Stop", command=self._toggle_running, width=9
        )
        self.run_button.pack(side="left", padx=(0, 4))
        ttk.Button(header, text="Reset (R)", command=self._do_reset).pack(
            side="left", padx=2
        )
        ttk.Button(header, text="Home (H)", command=self._do_home).pack(
            side="left", padx=2
        )
        ttk.Button(header, text="Print (P)", command=self._do_print).pack(
            side="left", padx=2
        )
        ttk.Button(
            header, text="Zoom in", command=lambda: self._zoom(ZOOM_IN_FACTOR)
        ).pack(side="left", padx=(10, 2))
        ttk.Button(
            header, text="Zoom out", command=lambda: self._zoom(ZOOM_OUT_FACTOR)
        ).pack(side="left", padx=2)
        ttk.Button(header, text="Fit view", command=self._fit_view).pack(
            side="left", padx=2
        )
        ttk.Checkbutton(
            header, text="Dry run", variable=self.dry_var,
            command=self._toggle_dry,
        ).pack(side="left", padx=(10, 2))
        ttk.Label(header, textvariable=self.mode_var, width=16, anchor="e").pack(
            side="right"
        )

        ttk.Label(main, textvariable=self.status_var, anchor="w").pack(
            fill="x", pady=(4, 0)
        )

        panes = ttk.Panedwindow(main, orient="horizontal")
        panes.pack(fill="both", expand=True, pady=(8, 0))
        canvas_frame = ttk.Frame(panes)
        side = ttk.Frame(panes, padding=(8, 0, 0, 0))
        panes.add(canvas_frame, weight=6)
        panes.add(side, weight=2)

        Figure, FigureCanvasTkAgg, NavigationToolbar2Tk = _load_tk_matplotlib()
        figure = Figure(figsize=(7.2, 4.6))
        axis = figure.add_subplot(111, projection="3d")
        figure.subplots_adjust(left=0.03, right=0.985, bottom=0.03, top=0.97)
        self.view = ra.RobotView(
            axis, self.config, grid_span=span(self.base_limits)
        )
        self.canvas = FigureCanvasTkAgg(figure, master=canvas_frame)
        canvas_widget = self.canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True)
        canvas_widget.bind("<MouseWheel>", self._on_mouse_wheel)
        canvas_widget.bind(
            "<Button-4>", lambda event: self._zoom(ZOOM_IN_FACTOR)
        )
        canvas_widget.bind(
            "<Button-5>", lambda event: self._zoom(ZOOM_OUT_FACTOR)
        )
        toolbar = NavigationToolbar2Tk(self.canvas, canvas_frame)
        toolbar.update()

        pose_frame = ttk.LabelFrame(side, text="Live pose", padding=6)
        pose_frame.pack(fill="x")
        pose_grid = ttk.Frame(pose_frame)
        pose_grid.pack(fill="x")
        pose_grid.columnconfigure(0, weight=1)
        for row, joint in enumerate(kc.JOINTS):
            ttk.Label(pose_grid, text=joint, anchor="w").grid(
                row=row, column=0, sticky="w", pady=1
            )
            value = tk.StringVar(value="0.00")
            ttk.Label(pose_grid, textvariable=value, width=9, anchor="e").grid(
                row=row, column=1, sticky="e", pady=1
            )
            self.pose_vars[joint] = value

        held_frame = ttk.LabelFrame(side, text="Keys held", padding=6)
        held_frame.pack(fill="x", pady=(8, 0))
        ttk.Label(
            held_frame, textvariable=self.active_var, wraplength=220,
            justify="left",
        ).pack(fill="x")

        help_frame = ttk.LabelFrame(side, text="Controls", padding=6)
        help_frame.pack(fill="both", expand=True, pady=(8, 0))
        ttk.Label(
            help_frame, text=kc.KEY_HELP, justify="left",
            font=("Consolas", 9),
        ).pack(anchor="nw")

    def _bind_keys(self) -> None:
        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.bind("<KeyRelease>", self._on_key_release)
        self.root.bind("<FocusOut>", self._on_focus_out)
        self.root.bind("<Unmap>", self._on_focus_out)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_key_press(self, event: tk.Event) -> Optional[str]:
        key = normalize_keysym(event.keysym)
        if key is None:
            return None
        self.held.add(key)
        if key in SCROLL_KEYS:
            return "break"
        return None

    def _on_key_release(self, event: tk.Event) -> Optional[str]:
        key = normalize_keysym(event.keysym)
        if key is None:
            return None
        self.held.discard(key)
        if key in SCROLL_KEYS:
            return "break"
        return None

    def _on_focus_out(self, event: Optional[tk.Event] = None) -> None:
        # Avoid a stuck jog if the user alt-tabs while a key is down.
        self.held.clear()
        self.controller.clear_edges()
        self.active_var.set("-")

    def _on_close(self) -> None:
        self._cancel_schedule()
        self.root.destroy()

    def _on_mouse_wheel(self, event: tk.Event) -> None:
        if event.delta > 0:
            self._zoom(ZOOM_IN_FACTOR)
        elif event.delta < 0:
            self._zoom(ZOOM_OUT_FACTOR)

    def _zoom(self, factor: float) -> None:
        candidate = zoom_within_bounds(self.view_limits, self.base_limits, factor)
        if candidate is None:
            self.status_var.set(
                "Zoom-in limit reached." if factor < 1.0
                else "Zoom-out limit reached."
            )
            return

        self.view_limits = candidate
        self.status_var.set(
            "Zoomed in." if factor < 1.0 else "Zoomed out."
        )
        self._refresh()

    def _fit_view(self) -> None:
        self.view_limits = self.base_limits
        self.status_var.set("View reset to the full workspace.")
        self._refresh()

    def _schedule(self) -> None:
        if self.after_id is not None or not self.running:
            return
        delay = max(1, int(self.settings.poll * 1000))
        self.after_id = self.root.after(delay, self._tick)

    def _cancel_schedule(self) -> None:
        if self.after_id is None:
            return
        try:
            self.root.after_cancel(self.after_id)
        except tk.TclError:
            pass
        self.after_id = None

    def _tick(self) -> None:
        self.after_id = None
        if not self.running:
            return

        now = time.perf_counter()
        dt = min(now - self.last_tick, 0.25)
        self.last_tick = now

        if not self.controller.tick(dt):
            self._stop("Stopped by keyboard. Last written pose kept.")
            return

        changed = (
            self.controller.last_written is None
            or kc.pose_changed(self.controller.pose, self.controller.last_written)
        )
        if changed and not self.settings.dry_run:
            try:
                kc.write_state_files(
                    self.controller.pose, self.settings.state, self.settings.mirror
                )
            except (OSError, RuntimeError) as error:
                self._stop(f"Write failed: {error}", show_error=True)
                return
            self.controller.last_written = dict(self.controller.pose)
            self.status_var.set(
                f"Wrote {self.settings.state.name} at {time.strftime('%H:%M:%S')}"
            )

        self._refresh()
        self._schedule()

    def _refresh(self) -> None:
        for joint, value in self.pose_vars.items():
            value.set(f"{self.controller.pose[joint]:7.2f}")
        self.active_var.set(", ".join(sorted(self.held)) or "-")

        mode = "RUNNING" if self.running else "STOPPED"
        if self.controller.home_target is not None:
            mode += "  HOME"
        if self.settings.dry_run:
            mode += "  DRY"
        self.mode_var.set(mode)

        if self.view is not None and self.canvas is not None:
            self.view.draw(
                state_to_angles(self.controller.pose),
                None,
                self.controller.pose["gripper"],
                fixed_limits=self.view_limits,
            )
            self.canvas.draw_idle()

    def _toggle_running(self) -> None:
        if self.running:
            self._stop("Paused. Last written pose kept.")
        else:
            self._start()

    def _start(self) -> None:
        if self.running:
            return
        self.running = True
        self.held.clear()
        self.controller.clear_edges()
        self.last_tick = time.perf_counter()
        if self.run_button is not None:
            self.run_button.configure(text="Stop")
        self.status_var.set("Running. Hold keys while this window has focus.")
        self._refresh()
        self._schedule()

    def _stop(self, message: str, show_error: bool = False) -> None:
        self.running = False
        self.held.clear()
        self.controller.clear_edges()
        self._cancel_schedule()
        if self.run_button is not None:
            self.run_button.configure(text="Start")
        self.status_var.set(message)
        self._refresh()
        if show_error:
            messagebox.showerror("DUM-E keyboard simulator", message)

    def _do_reset(self) -> None:
        self.controller.reset()
        self.status_var.set("Reset to the pose captured at startup.")
        self._refresh()

    def _do_home(self) -> None:
        self.controller.go_home()
        self.status_var.set("Moving smoothly to the home pose.")
        self._refresh()

    def _do_print(self) -> None:
        self.controller.print_pose()

    def _toggle_dry(self) -> None:
        self.settings.dry_run = bool(self.dry_var.get())
        if self.settings.dry_run:
            self.status_var.set("Dry run: no state files will be written.")
        else:
            self.status_var.set("Live writes enabled.")
        self._refresh()


def main(argv: Optional[list[str]] = None) -> int:
    args = kc.build_parser().parse_args(argv)
    if args.poll <= 0:
        print("--poll must be greater than zero.", file=sys.stderr)
        return 2
    if min(args.speed, args.roll_speed, args.grip_speed) <= 0:
        print("Speeds must be greater than zero.", file=sys.stderr)
        return 2

    mirror = None if args.no_mirror or args.state != kc.ROOT_STATE_FILE else kc.MIND_STATE_FILE
    settings = kc.Settings(
        state=args.state,
        mirror=mirror,
        poll=args.poll,
        speed=args.speed,
        roll_speed=args.roll_speed,
        grip_speed=args.grip_speed,
        dry_run=args.dry_run,
    )

    try:
        root = tk.Tk()
    except tk.TclError as error:
        print(f"Keyboard simulator error: {error}", file=sys.stderr)
        return 2

    try:
        app = KeyboardSimulator(root, settings)
    except Exception as error:
        print(f"Keyboard simulator error: {error}", file=sys.stderr)
        root.destroy()
        return 2

    _ = app  # keep the simulator alive for the duration of the main loop
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
