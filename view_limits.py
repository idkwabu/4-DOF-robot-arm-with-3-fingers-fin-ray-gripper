"""Shared view-box and pacing helpers for the Tkinter arm simulators."""

from __future__ import annotations

import math
from typing import Iterable, Optional, cast

Limits = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]

ZOOM_IN_FACTOR = 0.9
ZOOM_OUT_FACTOR = 1.0 / ZOOM_IN_FACTOR
MIN_ZOOM_FRACTION = 0.05
MAX_ZOOM_FRACTION = 20.0
GRID_STEP_MM = 300.0

# Wall-clock paced animation: extra samples make motion smoother without
# making the move longer. A slow redraw skips frames instead of stretching it.
VIZ_ANIM_FRAMES = 60
VIZ_ANIM_FRAME_MS = 16


def zoom_limits(
    limits: Iterable[tuple[float, float]],
    factor: float,
    anchor: Optional[Iterable[float]] = None,
) -> Limits:
    """Scale a 3-axis view box, anchored at the origin by default.

    Arm simulations keep ``(0, 0, 0)`` inside every view so the X=0/Y=0/Z=0
    planes always meet at the arm origin.  Pass ``anchor`` only for a generic
    centre-preserving zoom.
    """
    if factor <= 0:
        raise ValueError("zoom factor must be greater than zero")
    pairs = tuple((float(low), float(high)) for low, high in limits)
    if len(pairs) != 3:
        raise ValueError("limits must contain exactly three axis pairs")
    centres = (0.0, 0.0, 0.0) if anchor is None else tuple(float(v) for v in anchor)
    if len(centres) != 3:
        raise ValueError("anchor must contain exactly three values")
    return cast(
        Limits,
        tuple(
            (
                centre + (low - centre) * factor,
                centre + (high - centre) * factor,
            )
            for (low, high), centre in zip(pairs, centres)
        ),
    )


def origin_centered_limits(limits: Iterable[tuple[float, float]]) -> Limits:
    """Return an equal-span box centred on ``(0, 0, 0)`` that encloses ``limits``.

    ``animation_limits()`` centres each axis on its own bounds, so the arm origin
    can sit off-centre. Drawing the grid planes from that box makes their visual
    centres (and therefore the apparent three-plane intersection) drift away from
    the arm. Re-centring on the origin makes every plane's centre and zero lines
    coincide with the arm origin.
    """
    pairs = tuple((float(low), float(high)) for low, high in limits)
    if len(pairs) != 3:
        raise ValueError("limits must contain exactly three axis pairs")
    half_span = max(max(abs(low), abs(high)) for low, high in pairs)
    if half_span <= 0.0:
        raise ValueError("view box must have a non-zero span")
    return ((-half_span, half_span), (-half_span, half_span), (-half_span, half_span))


def grid_ticks(
    low: float,
    high: float,
    step: float = GRID_STEP_MM,
) -> tuple[float, ...]:
    """World-space grid ticks at a fixed millimetre step.

    The default scale is ``0, 300, 600, 900, ...`` (and their negatives), so
    every grid line lands on a round physical position.  Zooming in shows fewer
    lines at the same spacing; zooming out reveals more.  Zero is included
    whenever the view contains the arm origin.
    """
    if step <= 0:
        raise ValueError("grid step must be greater than zero")
    low, high = float(low), float(high)
    if high < low:
        low, high = high, low
    first = math.floor(low / step)
    last = math.ceil(high / step)
    tolerance = step * 1e-9
    return tuple(
        value
        for index in range(first, last + 1)
        if (value := index * step) >= low - tolerance
        and value <= high + tolerance
    )


def contains_origin(limits: Iterable[tuple[float, float]]) -> bool:
    """Return whether ``(0, 0, 0)`` is inside the view box."""
    return all(low <= 0.0 <= high for low, high in limits)


def span(limits: Iterable[tuple[float, float]]) -> float:
    """Return the shared axis span of a cubic view box."""
    first = next(iter(limits))
    return first[1] - first[0]


def box_aspect_for_limits(
    limits: Iterable[tuple[float, float]],
) -> tuple[float, float, float]:
    """Matplotlib box aspect that gives every axis the same mm-to-screen scale.

    ``set_box_aspect((1, 1, 1))`` only means equal scale when all three axis
    spans are equal.  Passing the spans themselves keeps a millimetre identical
    on X, Y and Z even when a demo uses a wide XY view and a shorter Z range.
    """
    pairs = tuple((float(low), float(high)) for low, high in limits)
    if len(pairs) != 3:
        raise ValueError("limits must contain exactly three axis pairs")
    spans = tuple(high - low for low, high in pairs)
    if any(value <= 0.0 for value in spans):
        raise ValueError("view box axes must have a positive span")
    return (spans[0], spans[1], spans[2])


def zoom_within_bounds(
    limits: Iterable[tuple[float, float]],
    base_limits: Iterable[tuple[float, float]],
    factor: float,
) -> Optional[Limits]:
    """Zoom about the origin unless the result leaves the allowed span range."""
    candidate = zoom_limits(limits, factor)
    base_span = span(base_limits)
    candidate_span = span(candidate)
    if candidate_span < base_span * MIN_ZOOM_FRACTION:
        return None
    if candidate_span > base_span * MAX_ZOOM_FRACTION:
        return None
    return candidate
