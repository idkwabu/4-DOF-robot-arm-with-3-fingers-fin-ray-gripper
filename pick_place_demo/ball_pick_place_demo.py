"""Standalone ball pick-and-place window for Dum-E.

Run with ``python pick_place_demo/ball_pick_place_demo.py`` from the project
root.  The window is a thin launcher: the reachability map, sequence logic,
state writes and controller all come from shared, tested modules.  The same
controller is used by the **Pick & place** mode in ``Dum-E.py``, including the
two-finger launcher.

Clicking a point in the blue 2D map places the ball at that exact coordinate
and previews a pose; it does not start the sequence.  **Run sequence** keeps
the spawn XY but rolls a fresh drop point and ball radius, then animates the
ten waypoints.  The **J3 mode** selector switches between `auto` (95–925 mm)
and strict `down` (95–550 mm); the map and 3D reach ring follow that choice.
Far down-mode picks hover inward at 500 mm and descend with a vertical tool.
The explicit *Mirror to motors* checkbox is off by default.
"""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BASE_DIR))

from pick_place_demo import pick_place_gui as gui  # noqa: E402
from movements import pick_place as pp             # noqa: E402
from movements import robot_arm as ra              # noqa: E402

# Re-exported names keep the standalone tests and older scripts working while
# the implementation lives in pick_place_demo/pick_place_gui.py and
# movements/pick_place.py.
from pick_place_demo.pick_place_gui import (        # noqa: E402,F401
    DEFAULT_STATUS,
    HOME_ANGLES,
    MAP_LIMIT_MM,
    JOINT3_MODES,
    PICK_INNER_RADIUS_MM,
    PICK_OUTER_RADIUS_MM,
    PICK_OUTER_RADIUS_DOWN_MM,
    SIM_FRAME_MM,
    VIEW_3D_LIMIT_MM,
    VIEW_3D_LIMITS,
    VIEW_3D_Z_MAX_MM,
    VIEW_3D_Z_MIN_MM,
    ZONES,
    draw_3d_reach_boundary,
    draw_3d_simulation_frame,
    draw_reachability_map,
    is_reachable_spawn,
    make_map_figure,
    new_map_canvas,
)
from movements.pick_place import (                 # noqa: E402,F401
    BALL_RADIUS_MAX_MM,
    BALL_RADIUS_MM,
    BALL_RADIUS_MIN_MM,
    HOME_OPENING,
    Frame,
)

CONFIG = ra.DEFAULT_CONFIG
solve_ik = gui.make_ik(CONFIG)
grip_point = gui.make_fk(CONFIG)


class BallPickPlaceDemo:
    """Tk window that hosts the shared pick-and-place controller."""

    def __init__(self, root: tk.Tk, config: ra.RobotConfig = CONFIG) -> None:
        self.root = root
        self.cfg = config
        self.root.title(
            f"DUM-E - Ball pick & place "
            f"({config.gripper_fingers}-finger gripper)"
        )
        self.mirror_var = tk.BooleanVar(value=False)
        self.j3_var = tk.StringVar(value="auto")
        self.status_var = tk.StringVar(value=DEFAULT_STATUS)
        self.limits = VIEW_3D_LIMITS

        self._build_widgets()
        self.controller = gui.PickPlaceController(
            root=self.root,
            config=self.cfg,
            view=self.view,
            canvas=self.canvas,
            map_ax=self.map_ax,
            map_canvas=self.map_canvas,
            run_btn=self.run_btn,
            stop_btn=self.stop_btn,
            clear_btn=self.clear_btn,
            status=self.status_var,
            mirror_var=self.mirror_var,
            draw_pose=self._draw_pose,
            home_angles=HOME_ANGLES,
            joint3_mode=self.j3_var.get(),
            on_reach_change=self._redraw_pick_reach,
        )
        self.map_canvas.mpl_connect(
            "button_press_event", self.controller.on_map_click
        )
        self.controller.reset()
        try:
            self.controller.publish_session_ready()
        except Exception:
            pass
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_widgets(self) -> None:
        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        controls = ttk.Frame(main, padding=(0, 0, 10, 0))
        controls.grid(row=0, column=0, sticky="ns")
        ttk.Label(
            controls, text="Ball pick & place", font=("Segoe UI", 12, "bold")
        ).grid(row=0, column=0, sticky="w", pady=(0, 8))
        ttk.Label(
            controls,
            text=(
                "Blue: reachable XY area. Green: drop tray.\n\n"
                "Click any point in the blue map area to place the ball\n"
                "at that exact coordinate and preview a pose; the\n"
                "sequence does not start until Run sequence.\n"
                f"Drop and radius ({BALL_RADIUS_MIN_MM:.0f}-"
                f"{BALL_RADIUS_MAX_MM:.0f} mm) are random on every run.\n"
                "The picked spawn point is kept until cleared.\n\n"
                "10-pose sequence:\n\n"
                "Home - Hover-pick - Descend - Close - Lift -\n"
                "Hover-drop - Descend - Open - Lift - Home\n\n"
                "Wrist roll: the arm chooses a world-fixed finger twist\n"
                "and animates it through joint4 / gripper_roll."
            ),
            justify="left", wraplength=280,
        ).grid(row=1, column=0, sticky="w")

        mode_row = ttk.Frame(controls)
        ttk.Label(mode_row, text="J3 mode:", font=("Segoe UI", 9)).pack(
            side="left"
        )
        mode_combo = ttk.Combobox(
            mode_row, values=JOINT3_MODES, state="readonly",
            textvariable=self.j3_var, width=8,
        )
        mode_combo.pack(side="left", padx=(4, 0))
        mode_combo.bind(
            "<<ComboboxSelected>>",
            lambda _event: self._set_joint3_mode(self.j3_var.get()),
        )
        mode_row.grid(row=2, column=0, sticky="w", pady=(2, 0))
        self.run_btn = ttk.Button(
            controls, text="Run sequence", state="disabled",
            command=lambda: self.controller.run(),
        )
        self.run_btn.grid(row=3, column=0, sticky="ew", pady=(10, 4))
        self.stop_btn = ttk.Button(
            controls, text="Stop", state="disabled",
            command=lambda: self.controller.stop(),
        )
        self.stop_btn.grid(row=4, column=0, sticky="ew")
        self.clear_btn = ttk.Button(
            controls, text="Clear selection", state="disabled",
            command=lambda: self.controller.reset(),
        )
        self.clear_btn.grid(row=5, column=0, sticky="ew", pady=(4, 0))
        ttk.Checkbutton(
            controls,
            text="Mirror to motors (moves hardware)",
            variable=self.mirror_var,
        ).grid(row=6, column=0, sticky="w", pady=(10, 0))
        ttk.Label(
            controls,
            text=("Off: only mind/robot_state.json is written.\n"
                  "On: root robot_state.json is written too, so a running\n"
                  "    motor_controller.py will drive the physical arm."),
            foreground="#8a2b2b", wraplength=280, justify="left",
        ).grid(row=7, column=0, sticky="w", pady=(2, 10))
        ttk.Label(
            controls, textvariable=self.status_var, wraplength=280,
            justify="left",
        ).grid(row=8, column=0, sticky="w")
        ttk.Label(
            controls, text="Spawn map - click in the blue area",
            font=("Segoe UI", 9, "bold"),
        ).grid(row=9, column=0, sticky="w", pady=(10, 2))

        map_figure, self.map_ax = gui.make_map_figure()
        self.map_canvas = gui.new_map_canvas(map_figure, master=controls)
        self.map_canvas.get_tk_widget().grid(row=10, column=0, sticky="ew")
        draw_reachability_map(
            self.map_ax, None, outer_radius=gui.reach_radius_for(
                self.j3_var.get()
            )
        )
        map_figure.tight_layout(pad=0.4)
        self.map_canvas.draw_idle()

        from matplotlib.figure import Figure

        figure = Figure(figsize=(8, 7))
        self.ax = figure.add_subplot(111, projection="3d")
        self.canvas = gui.new_map_canvas(figure, master=main)
        self.canvas.get_tk_widget().grid(row=0, column=1, sticky="nsew")

        self.view = ra.RobotView(
            self.ax, self.cfg, zones=ZONES, ball_radius=pp.BALL_RADIUS_MM
        )
        self.ax.view_init(elev=35, azim=-60)
        draw_3d_reach_boundary(
            self.ax, outer_radius=gui.reach_radius_for(self.j3_var.get())
        )
        draw_3d_simulation_frame(self.ax)
        self.view.draw(HOME_ANGLES, None, HOME_OPENING, self.limits)
        self.canvas.draw_idle()

    # -- controller shorthands used by older callers/tests ---------------
    def _draw_pose(self, angles, opening) -> None:
        self.view.draw(angles, None, opening, self.limits)

    def _redraw_pick_reach(self, mode: str, radius: float) -> None:
        """Rebuild the 3D reach ring when the J3 approach mode changes."""
        self.view.clear()
        draw_3d_reach_boundary(self.ax, outer_radius=radius)
        draw_3d_simulation_frame(self.ax)
        self._draw_pose(HOME_ANGLES, HOME_OPENING)
        self.canvas.draw_idle()

    def _set_joint3_mode(self, value: str) -> None:
        """Combobox command shared by tests and older callers."""
        self.j3_var.set(value)
        self.controller.set_joint3_mode(value)

    def _draw_map(self) -> None:
        self.controller.draw_map()

    def _draw_frame(self, frame: Frame) -> None:
        self.controller.draw_frame(frame)

    def _prepare(self, pick_xy, drop_xy, *, ball_radius=None) -> bool:
        return self.controller.prepare(
            pick_xy, drop_xy, ball_radius=ball_radius
        )

    def _preview_selected(self) -> bool:
        return self.controller.preview_selected()

    def _select_spawn_point(self, x: float, y: float) -> None:
        self.controller.select_spawn_point(x, y)

    def _on_map_click(self, event) -> None:
        self.controller.on_map_click(event)

    def _clear_selection(self) -> None:
        self.controller.reset()

    def _run(self) -> None:
        self.controller.run()

    def _finish(self, message: str) -> None:
        self.controller.finish(message)

    def _stop(self, message: str | None = None) -> None:
        self.controller.stop(message)

    def close(self) -> None:
        self.controller.close()
        self.root.destroy()

    # State delegated so existing smoke/tests can inspect the window.
    @property
    def rng(self):
        return self.controller.rng

    @rng.setter
    def rng(self, value) -> None:
        self.controller.rng = value

    @property
    def spawn_xy(self):
        return self.controller.spawn_xy

    @spawn_xy.setter
    def spawn_xy(self, value) -> None:
        self.controller.spawn_xy = value

    @property
    def spawn_point(self):
        return self.controller.spawn_point

    @property
    def drop_point(self):
        return self.controller.drop_point

    @property
    def ball_radius(self):
        return self.controller.ball_radius

    @ball_radius.setter
    def ball_radius(self, value) -> None:
        self.controller.ball_radius = value

    @property
    def frames(self):
        return self.controller.frames

    @property
    def waypoints(self):
        return self.controller.waypoints


def main() -> None:
    import matplotlib

    matplotlib.use("TkAgg")
    root = tk.Tk()
    BallPickPlaceDemo(root)
    root.mainloop()


if __name__ == "__main__":
    main()
