"""Shared zoom/view-box behaviour for the Tk arm windows.

The three desktop apps all keep a base view box, a zoomed view box and a zoom
factor.  The helpers here own the state transitions; each app keeps thin
methods because tests and older callers invoke them directly.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from gui.view_limits import (
    Limits,
    ZOOM_IN_FACTOR,
    ZOOM_OUT_FACTOR,
    span,
    zoom_limits,
    zoom_within_bounds,
)


def grid_span(owner: Any) -> Optional[float]:
    """Return the unzoomed span that fixes grid spacing and guide lengths."""
    base = (
        getattr(owner, "_anim_base_limits", None)
        or getattr(owner, "base_view_limits", None)
    )
    return span(base) if base else None


def ensure_view_limits(
    owner: Any,
    limits_for_pose: Callable[..., Limits],
    fallback_pose: Any,
    angles: Any = None,
    target: Any = None,
    opening: Optional[float] = None,
) -> Limits:
    """Create the persistent view box on first draw, preserving zoom."""
    if owner.view_limits is None or owner.base_view_limits is None:
        pose = angles or getattr(owner, "_angles", None) or fallback_pose
        base = limits_for_pose(pose, target, opening)
        owner.base_view_limits = base
        owner.view_limits = zoom_limits(base, owner.zoom_factor)
    limits = owner.view_limits
    assert limits is not None
    return limits


def zoom_by(owner: Any, factor: float) -> None:
    """Zoom about the arm origin without letting the view cross a bound."""
    ensure_view_limits(owner, owner._limits_for_pose, _fallback_for(owner))
    current = owner.view_limits
    base = owner.base_view_limits
    if current is None or base is None:
        return
    candidate = zoom_within_bounds(current, base, factor)
    if candidate is None:
        return
    owner.view_limits = candidate
    owner.zoom_factor *= factor
    anim_base = getattr(owner, "_anim_base_limits", None)
    if anim_base is not None:
        owner._anim_limits = zoom_limits(anim_base, owner.zoom_factor)
    owner._redraw_current_pose()


def fit_view(owner: Any) -> None:
    """Restore the unzoomed view box."""
    ensure_view_limits(owner, owner._limits_for_pose, _fallback_for(owner))
    base = owner.base_view_limits
    if base is None:
        return
    owner.zoom_factor = 1.0
    owner.view_limits = base
    if getattr(owner, "_anim_base_limits", None) is not None:
        owner._anim_limits = owner._anim_base_limits
    owner._redraw_current_pose()


def on_mouse_wheel(event: Any, zoom: Callable[[float], None]) -> None:
    """Map a Tk mouse wheel event to one of the shared zoom factors."""
    if event.delta > 0:
        zoom(ZOOM_IN_FACTOR)
    elif event.delta < 0:
        zoom(ZOOM_OUT_FACTOR)


def _fallback_for(owner: Any) -> Any:
    """Best-effort fallback pose used when a zoom happens before the first draw."""
    fallback = getattr(owner, "_view_fallback_pose", None)
    if fallback is not None:
        return fallback
    state = getattr(owner, "state", None)
    if state is not None:
        from core.state_utils import state_to_angles

        return state_to_angles(state)
    import robot_arm as ra

    return ra.HOME_ANGLES


