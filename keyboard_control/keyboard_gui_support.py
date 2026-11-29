"""Tk-facing helpers shared by the Dum-E host and keyboard simulator.

The two windows differ in layout and state-file policy, but their key handling,
run-state text and poll/write gates are the same.  The app classes keep their
method names as thin wrappers because tests and older callers invoke them.
"""
from __future__ import annotations

import sys
import time
import tkinter as tk
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _directory in (REPO_ROOT, HERE, REPO_ROOT / "movements"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import keyboard_control as kc  # noqa: E402


def bind_root_keys(
    root: Any,
    press: Callable[[tk.Event], Any],
    release: Callable[[tk.Event], Any],
    focus_out: Optional[Callable[..., Any]] = None,
    close: Optional[Callable[[], Any]] = None,
) -> None:
    """Install the keyboard bindings shared by both Tk windows."""
    root.bind("<KeyPress>", press)
    root.bind("<KeyRelease>", release)
    if focus_out is not None:
        root.bind("<FocusOut>", focus_out)
        root.bind("<Unmap>", focus_out)
    if close is not None:
        root.protocol("WM_DELETE_WINDOW", close)


def focus_is_text_entry(widget: Any) -> bool:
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


def key_press(
    keysym: str,
    held: set[str],
    *,
    enabled: bool = True,
    in_text_entry: bool = False,
    scroll_keys: Iterable[str] = kc.SCROLL_KEYS,
) -> Optional[str]:
    """Add a normalized key to ``held`` and block scrolling keys when needed."""
    if not enabled or in_text_entry:
        return None
    key = kc.normalize_keysym(keysym)
    if key is None:
        return None
    held.add(key)
    return "break" if key in scroll_keys else None


def key_release(
    keysym: str,
    held: set[str],
    *,
    enabled: bool = True,
    in_text_entry: bool = False,
    scroll_keys: Iterable[str] = kc.SCROLL_KEYS,
) -> Optional[str]:
    """Drop a normalized key from ``held``, even if focus moved to text."""
    if not enabled:
        return None
    key = kc.normalize_keysym(keysym)
    if key is None:
        return None
    held.discard(key)
    return "break" if key in scroll_keys and not in_text_entry else None


def clear_keys(held: set[str], controller: Any) -> None:
    """Forget held keys and edge state so an alt-tab cannot leave a stuck jog."""
    held.clear()
    clear_edges = getattr(controller, "clear_edges", None)
    if callable(clear_edges):
        clear_edges()


def mode_text(running: bool, home_target: Any = None, dry_run: bool = False) -> str:
    """Format the RUNNING/STOPPED, HOME and DRY mode flags."""
    mode = "RUNNING" if running else "STOPPED"
    if home_target is not None:
        mode += "  HOME"
    if dry_run:
        mode += "  DRY"
    return mode


def schedule_after(
    root: Any,
    job: Optional[str],
    running: bool,
    poll: float,
    callback: Callable[[], Any],
) -> Optional[str]:
    """Queue one poll tick unless one is already pending or the loop stopped."""
    if job is not None or not running:
        return job
    return root.after(max(1, int(poll * 1000)), callback)


def cancel_after(root: Any, job: Optional[str]) -> None:
    """Cancel a pending Tk job, ignoring an already-destroyed root."""
    if job is None:
        return
    try:
        root.after_cancel(job)
    except tk.TclError:
        pass


def tick_delta(last_tick: float, now: Optional[float] = None) -> tuple[float, float]:
    """Return the clamped elapsed time and the timestamp used for it."""
    if now is None:
        now = time.perf_counter()
    return min(now - last_tick, 0.25), now


def pose_write_status(
    controller: Any,
    settings: kc.Settings,
    writer: Callable[..., None] = kc.write_state_files,
) -> tuple[Optional[str], bool]:
    """Write a changed pose; return ``(status, failed)``.

    The caller decides whether to display a successful write.  The Dum-E host
    only refreshes its pose panel; the standalone simulator shows the timestamp.
    """
    changed = (
        controller.last_written is None
        or kc.pose_changed(controller.pose, controller.last_written)
    )
    if not changed or settings.dry_run:
        return None, False
    try:
        writer(controller.pose, settings.state, settings.mirror)
    except (OSError, RuntimeError) as error:
        return f"Write failed: {error}", True
    controller.last_written = dict(controller.pose)
    return f"Wrote {settings.state.name} at {time.strftime('%H:%M:%S')}", False
