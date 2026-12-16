"""Shared wall-clock animation state machine for the Tk arm windows.

The frame scheduler is identical in the main host and the movement GUI: it
targets absolute 16 ms ticks and skips frames after a slow redraw so the move
keeps its wall-clock duration.  The app classes keep their original method
names as thin wrappers because tests call them directly.
"""
from __future__ import annotations

import time
import tkinter as tk
from typing import Any, Callable, Optional

from gui.view_limits import VIZ_ANIM_FRAME_MS, origin_centered_limits, zoom_limits


def prepare(
    owner: Any,
    goal: Any,
    opening: Optional[float],
    target: Any,
    from_opening: Optional[float],
    start: Any,
    *,
    interpolate_joints: Callable[..., tuple],
    interpolate_opening: Callable[..., tuple],
    limits_for_frames: Callable[..., Any],
) -> None:
    """Build frames, openings and stable view limits for one move."""
    config = owner.cfg
    target_opening = config.gripper_opening if opening is None else opening
    if from_opening is None:
        from_opening = target_opening
    start_angles = start if start is not None else (
        getattr(owner, "_current_angles", None)
        or getattr(owner, "_angles", None)
        or goal
    )
    owner._anim_frames = interpolate_joints(start_angles, goal)
    owner._anim_openings = interpolate_opening(
        from_opening, target_opening, len(owner._anim_frames)
    )
    owner._anim_opening = target_opening
    owner._anim_base_limits = origin_centered_limits(
        limits_for_frames(owner._anim_frames, owner._anim_openings, target)
    )
    owner._anim_limits = zoom_limits(owner._anim_base_limits, owner.zoom_factor)
    if owner.view_limits is None:
        owner.base_view_limits = owner._anim_base_limits
        owner.view_limits = owner._anim_limits
    owner._anim_idx = 0
    owner._anim_target = target
    owner._anim_stop_requested = False
    owner._anim_start = time.perf_counter()
    owner._anim_tick = 1


def step(
    owner: Any,
    *,
    frame_ms: float = VIZ_ANIM_FRAME_MS,
    draw_frame: Optional[Callable[[Any, Optional[float], Any, Any], None]] = None,
    on_frame: Optional[Callable[[Any, Optional[float], int, int], None]] = None,
) -> None:
    """Draw the frame due now and schedule the next absolute tick."""
    if not owner._anim_frames or owner._anim_stop_requested:
        owner._anim_finish()
        return
    frame_count = len(owner._anim_frames)
    duration_ms = (frame_count - 1) * frame_ms
    now = time.perf_counter()
    elapsed_ms = (now - owner._anim_start) * 1000.0
    progress = min(1.0, elapsed_ms / duration_ms) if duration_ms > 0 else 1.0
    index = min(int(progress * (frame_count - 1)), frame_count - 1)
    owner._anim_idx = index + 1
    if draw_frame is None:
        owner._draw(
            owner._anim_frames[index], owner._anim_openings[index],
            owner._anim_target, owner._anim_limits,
        )
    else:
        draw_frame(
            owner._anim_frames[index], owner._anim_openings[index],
            owner._anim_target, owner._anim_limits,
        )
    if on_frame is not None:
        try:
            on_frame(owner._anim_frames[index], owner._anim_openings[index], index, frame_count)
        except Exception:
            pass
    if index >= frame_count - 1:
        owner._anim_finish()
        return

    # Aim at the next absolute tick, not "N ms after this draw finished".
    owner._anim_tick = max(owner._anim_tick, index + 1)
    next_at = owner._anim_start + owner._anim_tick * frame_ms / 1000.0
    delay_ms = max(0.0, (next_at - time.perf_counter()) * 1000.0)
    if owner._anim_stop_requested:
        return
    try:
        owner._anim_job = owner.root.after(int(delay_ms), owner._anim_step)
    except tk.TclError:
        owner._anim_finish()


def stop(owner: Any) -> None:
    """Request a stop and let the app cancel its timer."""
    owner._anim_stop_requested = True
    owner._cancel_anim_job()
    owner._anim_finish()


def finish(owner: Any, *, canvas_attr: str = "viz_canvas") -> None:
    """Restore controls and adopt the animation's fixed view box."""
    owner._anim_job = None
    canvas = getattr(owner, canvas_attr, None)
    if canvas is not None:
        canvas.draw_idle()
    owner.viz_anim_btn.configure(text="Animate")
    owner.viz_plot_btn.configure(state="normal")
    if getattr(owner, "_anim_base_limits", None) is not None:
        owner.base_view_limits = owner._anim_base_limits
        owner.view_limits = owner._anim_limits

