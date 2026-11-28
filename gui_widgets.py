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
from typing import Optional

UI_FONT = ("Segoe UI", 9)
VALUE_FONT = ("Consolas", 9)
JOINT_LABEL_WIDTH = 10
JOINT_ENTRY_WIDTH = 8
UI_PAD_X = 8
UI_PAD_Y = 4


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
