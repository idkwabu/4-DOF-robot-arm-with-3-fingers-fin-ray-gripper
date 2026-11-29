"""Small Tk widgets shared by the DUM-E desktop applications.

These helpers used to be duplicated in ``Dum-E.py`` and
``movements/robot_arm_gui.py``.  Keeping them here means both windows get the
same entry/spinbox behaviour and the same visual metrics without either app
having to import the other app module.
"""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk
from typing import Literal, Mapping, Optional, cast

UI_FONT = ("Segoe UI", 9)
VALUE_FONT = ("Consolas", 9)
JOINT_LABEL_WIDTH = 10
JOINT_ENTRY_WIDTH = 8
UI_PAD_X = 8
UI_PAD_Y = 4
JOINT_TOP_PAD = 8


class _Output(ttk.Frame):
    """A scrollable, read-only text area for a tab's results."""

    def __init__(self, parent, height: int = 11) -> None:
        super().__init__(parent)
        self.text = tk.Text(self, height=height, state="disabled", wrap="word",
                            font=("Consolas", 10))
        scroll = ttk.Scrollbar(self, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def show(self, message: str) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", message.rstrip() + "\n")
        self.text.configure(state="disabled")


class _Field(ttk.Frame):
    """A labelled number entry; the opening field may be left blank."""

    def __init__(self, parent, label: str, default: str, width: int = 10,
                 pack: bool = True, label_width: int = 18,
                 font: Optional[tuple] = None, expand: bool = True) -> None:
        super().__init__(parent)
        self.var = tk.StringVar(value=default)
        ttk.Label(self, text=label, width=label_width, anchor="w",
                  font=font or UI_FONT).pack(side="left", padx=(0, 4))
        self.entry = ttk.Entry(self, textvariable=self.var, width=width,
                               font=font or UI_FONT)
        self.entry.pack(side="left", fill="x", expand=expand)
        if pack:
            self.pack(fill="x", pady=2)

    def get(self) -> str:
        return self.var.get().strip()


class _SpinField(_Field):
    """A compact labelled spinbox constrained to a joint's configured range."""

    def __init__(self, parent, label: str, default: str,
                 limits: tuple[float, float], width: int = JOINT_ENTRY_WIDTH,
                 label_width: int = JOINT_LABEL_WIDTH) -> None:
        super().__init__(parent, label, default, width=width, pack=False,
                         label_width=label_width, font=VALUE_FONT, expand=False)
        # Replace the plain entry built by _Field with a bounded spinbox.
        self.entry.destroy()
        low, high = limits
        increment = 0.05 if high <= 1.0 else 1.0
        self.entry = ttk.Spinbox(
            self, from_=low, to=high, increment=increment,
            textvariable=self.var, width=width, font=VALUE_FONT,
        )
        self.entry.pack(side="left")


def _req_float(field: _Field, name: str) -> float:
    raw = field.get()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid {name}: {raw!r} is not a number.") from exc
    if not math.isfinite(value):
        raise ValueError(f"Invalid {name}: {raw!r} is not finite.")
    return value


def _opt_opening(field: _Field) -> Optional[float]:
    raw = field.get()
    if raw == "":
        return None
    value = _req_float(field, "opening")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"Invalid opening: must be in [0, 1]; got {value!r}.")
    return value


def _same_pose(a, b, tol: float = 1e-3) -> bool:
    """True when two poses are numerically the same joint position."""
    return all(
        abs(getattr(a, field) - getattr(b, field)) <= tol
        for field in ("theta_base", "joint1", "joint2", "joint3", "gripper_roll")
    )


def _same_opening(a: Optional[float], b: Optional[float], tol: float = 1e-6) -> bool:
    """True when two grip openings are numerically equal (None == None)."""
    if a is None or b is None:
        return a is b
    return abs(a - b) <= tol


def grid_field(
    parent,
    name: str,
    label: str,
    default: str,
    row: int,
    column: int,
    owner,
    *,
    limits: Optional[tuple[float, float]] = None,
    columnspan: int = 1,
    sticky: str = "w",
    width: int = JOINT_ENTRY_WIDTH,
    label_width: int = JOINT_LABEL_WIDTH,
    font: Optional[tuple] = VALUE_FONT,
    expand: bool = False,
    top_pad_first_row: bool = False,
) -> _Field:
    """Grid a labelled field onto ``owner`` using the shared visual metrics."""
    if limits is None:
        field: _Field = _Field(
            parent, label, default, width=width, pack=False,
            label_width=label_width, font=font, expand=expand,
        )
    else:
        field = _SpinField(parent, label, default, limits)
    top = UI_PAD_Y + JOINT_TOP_PAD if top_pad_first_row and row == 0 else UI_PAD_Y
    field.grid(
        row=row, column=column, columnspan=columnspan, sticky=sticky,
        padx=(0, UI_PAD_X), pady=(top, UI_PAD_Y),
    )
    setattr(owner, name, field)
    return field


def grid_joint_field(
    parent, name: str, label: str, default: str,
    limits: tuple[float, float], row: int, column: int, owner,
    *, top_pad_first_row: bool = False,
) -> _SpinField:
    """Grid a bounded joint field; Dum-E's first row needs extra top padding."""
    return cast(
        _SpinField,
        grid_field(
            parent, name, label, default, row, column, owner, limits=limits,
            top_pad_first_row=top_pad_first_row,
        ),
    )


def grid_compact_field(
    parent, name: str, label: str, default: str,
    row: int, column: int, owner,
    *,
    limits: Optional[tuple[float, float]] = None,
    columnspan: int = 1,
    top_pad_first_row: bool = False,
    sticky: str = "w",
) -> _Field:
    """Grid a target/roll field with the same metrics as the joint fields."""
    return grid_field(
        parent, name, label, default, row, column, owner, limits=limits,
        columnspan=columnspan, sticky=sticky,
        top_pad_first_row=top_pad_first_row,
    )


def grid_combo(
    parent,
    name: str,
    label: str,
    values: list[str] | tuple[str, ...],
    default: str,
    row: int,
    column: int,
    owner,
    *,
    width: int = 10,
    label_width: int = 18,
    font: Optional[tuple] = UI_FONT,
    columnspan: int = 1,
    sticky: str = "ew",
    fill: Literal["none", "x", "y", "both"] = "x",
    expand: bool = True,
) -> ttk.Combobox:
    """Grid a labelled combobox and expose it as ``owner.<name>``."""
    cell = ttk.Frame(parent)
    cell.grid(
        row=row, column=column, columnspan=columnspan, sticky=sticky,
        padx=(0, UI_PAD_X), pady=UI_PAD_Y,
    )
    ttk.Label(cell, text=label, width=label_width, anchor="w",
              font=font or UI_FONT).pack(side="left")
    combo = ttk.Combobox(cell, values=values, width=width,
                         state="readonly", font=font or UI_FONT)
    combo.set(default)
    combo.pack(side="left", fill=fill, expand=expand)
    setattr(owner, name, combo)
    return combo


def grid_compact_combo(
    parent, name: str, label: str, values: list[str] | tuple[str, ...], default: str,
    row: int, column: int, owner, *, columnspan: int = 1,
) -> ttk.Combobox:
    """Grid a combobox with the compact joint/value metrics."""
    return grid_combo(
        parent, name, label, values, default, row, column, owner,
        width=JOINT_ENTRY_WIDTH, label_width=JOINT_LABEL_WIDTH,
        font=VALUE_FONT, columnspan=columnspan, sticky="w",
        fill="none", expand=False,
    )


def joint_values_grid(
    owner,
    parent,
    prefix: str,
    joint_limits: Mapping[str, tuple[float, float]],
    *,
    columns: int = 2,
    top_pad_first_row: bool = False,
    base: str = "45.0",
    j1: str = "30.0",
    j2: str = "-20.0",
    j3: str = "-60.0",
    roll: str = "0.0",
    opening: str = "0.0",
    j3_name: Optional[str] = None,
    j4_name: Optional[str] = None,
    open_name: Optional[str] = None,
    roll_alias: Optional[str] = None,
) -> ttk.Frame:
    """Build the aligned six-value grid used by both desktop apps."""
    if columns < 1:
        raise ValueError("columns must be at least 1")
    grid = ttk.Frame(parent)
    for column in range(columns):
        grid.columnconfigure(column, weight=1, uniform=f"joint{columns}")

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
        limits = (0.0, 1.0) if key == "opening" else joint_limits[key]
        grid_joint_field(
            grid, name, label, default, limits,
            index // columns, index % columns, owner,
            top_pad_first_row=top_pad_first_row,
        )
    setattr(owner, roll_alias, getattr(owner, j4_name))
    return grid


def target_values_grid(
    owner,
    parent,
    prefix: str,
    *,
    columns: int,
    joint_limits: Mapping[str, tuple[float, float]],
    j3_choices: list[str] | tuple[str, ...],
    j3_name: Optional[str] = None,
    top_pad_first_row: bool = False,
) -> ttk.Frame:
    """Build the aligned XYZ/J3/J2/grip/roll grid used by both desktop apps."""
    if columns < 1:
        raise ValueError("columns must be at least 1")
    grid = ttk.Frame(parent)
    for column in range(columns):
        grid.columnconfigure(column, weight=1, uniform=f"target{columns}")

    j3_name = j3_name or f"{prefix}_j3"
    fields: tuple[tuple[str, str, str, str, Optional[tuple[float, float]]], ...] = (
        (f"{prefix}_x", "X (mm)", "300.0", "field", None),
        (f"{prefix}_y", "Y (mm)", "120.0", "field", None),
        (f"{prefix}_z", "Z (mm)", "150.0", "field", None),
        (j3_name, "J3 mode", "auto", "combo", None),
        (f"{prefix}_mode", "J2 pose", "up", "combo", None),
        (f"{prefix}_open_t", "Grip 0..1", "0.0", "field", (0.0, 1.0)),
        (f"{prefix}_roll_t", "J4 roll", "", "field",
         joint_limits["gripper_roll"]),
    )
    for index, (name, label, default, kind, limits) in enumerate(fields):
        row, column = divmod(index, columns)
        if kind == "combo":
            values = j3_choices if name == j3_name else ("up", "down")
            grid_compact_combo(
                grid, name, label, values, default, row, column, owner
            )
        else:
            grid_compact_field(
                grid, name, label, default, row, column, owner, limits=limits,
                top_pad_first_row=top_pad_first_row,
            )
    note_row = (len(fields) - 1) // columns
    ttk.Label(grid, text="blank = current roll", font=UI_FONT,
              anchor="w").grid(
        row=note_row, column=1, columnspan=max(1, columns - 1), sticky="w",
        padx=(0, UI_PAD_X), pady=UI_PAD_Y,
    )
    return grid


_TK_MATPLOTLIB: Optional[tuple] = None


def load_tk_matplotlib() -> tuple:
    """Initialise and return ``(Figure, FigureCanvasTkAgg, Toolbar)`` lazily."""
    global _TK_MATPLOTLIB
    if _TK_MATPLOTLIB is None:
        import matplotlib

        matplotlib.use("TkAgg")  # select the backend before importing its canvas
        from matplotlib.backends._backend_tk import NavigationToolbar2Tk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d)

        _TK_MATPLOTLIB = (Figure, FigureCanvasTkAgg, NavigationToolbar2Tk)
    return _TK_MATPLOTLIB


def new_figure(size: tuple[float, float]):
    Figure, _, _ = load_tk_matplotlib()
    return Figure(figsize=size)


def new_canvas(figure, master):
    _, FigureCanvasTkAgg, _ = load_tk_matplotlib()
    canvas = FigureCanvasTkAgg(figure, master=master)
    canvas.get_tk_widget().pack(fill="both", expand=True)
    return canvas


def new_toolbar(canvas, master) -> None:
    _, _, NavigationToolbar2Tk = load_tk_matplotlib()
    NavigationToolbar2Tk(canvas, master).update()
