"""Pure ball pick-and-place sequencing for the Dum-E arm.

This module deliberately knows nothing about Tk, JSON files or hardware.  It
turns two clicked XY positions into the ten waypoints from
``ball_grabbing_plan.txt`` and then into animated frames.  IK and FK are
injected by the caller so the same code can drive the live GUI, a standalone
demo, or tests with fake solvers.

Coordinates are world millimetres.  ``z_pick`` and ``z_drop`` are SURFACE
heights; the grip point aims at the ball centre, ``surface + ball_radius``.
The hover height is ``max(z_pick, z_drop) + 150 mm`` as specified by the plan.
In ``joint3="auto"`` mode each point first tries the straight-down wrist; only
when that is outside the joint limits does the free wrist take over and back the
hover XY off along the grasp tool axis.  That keeps a vertical approach wherever
the arm can make one while still reaching the outer annulus.  Callers can instead
select ``joint3="down"`` with the smaller ``PICK_PLANE_DOWN`` annulus to make the
vertical wrist mandatory; far picks hover at an inward radius and descend along
the vertical-tool reach envelope.  The default roll
mode is ``"world"``: the arm commands the wrist angle that keeps one finger
world-aligned, and the interpolator animates that twist as ``gripper_roll``.
A caller can still pass an explicit numeric roll to disable this choice.

The pick surface is an open XY plane.  Callers supply the spawn point; the
ball demo uses a 2D reachability map and accepts any coordinate in the safe
annulus.  The drop remains a bounded green tray.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable

from movements import robot_arm as ra

# Physical/demo defaults.  The gripper is normalized closure: 0 = open, 1 = shut.
# The ball radius has one source of truth: the renderer's visual sphere.
BALL_RADIUS_MM = ra.BALL_RADIUS_MM
BALL_RADIUS_MIN_MM = 20.0
BALL_RADIUS_MAX_MM = 40.0
COLLISION_MARGIN_MM = 5.0
HOVER_CLEARANCE_MM = 150.0
GRIPPER_OPEN = 0.0
HOME_OPENING = 0.5
JOINT3_MODE: float | str = "auto"
VERTICAL_JOINT3_MODE = "down"
JOINT3_MODES: tuple[str, ...] = ("auto", "down")
# A straight-down tool can only hover to ~507.54 mm at z=190 before joint3 hits
# -120 deg.  Farther picks hover at this inward radius, then descend diagonally
# with the tool still vertical.  The grasp itself reaches ~625.6 mm.
DOWN_HOVER_RADIUS_MM = 500.0
WORLD_ROLL_MODE = "world"
JOINT2_UP = True
SERVO_DWELL_S = 0.2

# Ball marker phases.  The ball is attached from Close through Open.
BALL_AT_PICK = "pick"
BALL_ATTACHED = "gripper"
BALL_AT_DROP = "drop"

IK = Callable[..., ra.JointAngles]
FK = Callable[[ra.JointAngles, float | None], ra.CartesianPoint]


@dataclass(frozen=True)
class PickPlane:
    """Open XY plane with a radius the arm can reach at grasp and hover."""

    name: str = "Pick plane"
    kind: str = "pick"
    surface_z: float = 0.0
    min_radius: float = 25.0
    max_radius: float = 1060.0

    def min_radius_for(
        self,
        ball_radius: float = 0.0,
        margin: float = 0.0,
    ) -> float:
        """Inner radius that keeps a sphere off the base platform."""
        return max(self.min_radius, ra.BASE_RADIUS_MM + float(ball_radius)
                   + float(margin))

    def contains(
        self,
        x: float,
        y: float,
        ball_radius: float = 0.0,
        margin: float = 0.0,
    ) -> bool:
        radius = math.hypot(float(x), float(y))
        return self.min_radius_for(ball_radius, margin) <= radius <= self.max_radius

    def clamp(
        self,
        x: float,
        y: float,
        ball_radius: float = 0.0,
        margin: float = 0.0,
    ) -> tuple[float, float]:
        """Keep a click in the reachable annulus, preserving its direction."""
        x, y = float(x), float(y)
        radius = math.hypot(x, y)
        lower = self.min_radius_for(ball_radius, margin)
        if radius == 0.0:
            return (lower, 0.0)
        if radius < lower:
            scale = lower / radius
        elif radius > self.max_radius:
            scale = self.max_radius / radius
        else:
            return (x, y)
        return (x * scale, y * scale)

    def sample(
        self,
        rng: Any,
        ball_radius: float = 0.0,
        margin: float = 0.0,
    ) -> tuple[float, float]:
        """Uniform random point over the annulus area, not just its radius."""
        generator = random if rng is None else rng
        angle = generator.uniform(0.0, 2.0 * math.pi)
        low = self.min_radius_for(ball_radius, margin)
        radius = math.sqrt(generator.uniform(low * low,
                                             self.max_radius * self.max_radius))
        return (radius * math.cos(angle), radius * math.sin(angle))


@dataclass(frozen=True)
class Zone:
    """A flat, axis-aligned workspace region the user can click."""

    name: str
    kind: str                 # "pick" or "drop"
    center_x: float
    center_y: float
    half_x: float
    half_y: float
    surface_z: float
    color: str = "tab:blue"
    rim_height: float = 0.0

    def contains(self, x: float, y: float) -> bool:
        return (
            self.center_x - self.half_x <= x <= self.center_x + self.half_x
            and self.center_y - self.half_y <= y <= self.center_y + self.half_y
        )

    def clamp(self, x: float, y: float) -> tuple[float, float]:
        """Keep a click inside the clickable rectangle."""
        return (
            min(max(float(x), self.center_x - self.half_x),
                self.center_x + self.half_x),
            min(max(float(y), self.center_y - self.half_y),
                self.center_y + self.half_y),
        )


# With joint3="auto" the free wrist reaches the full practical annulus.  1060 mm
# is a small safety margin inside the ~1066 mm limit-valid circular reach with
# joint2_up=True; it was checked over a full circle at grasp and hover heights
# for every ball radius.  Smaller centres are reserved for the base platform.
PICK_PLANE = PickPlane(max_radius=1060.0)

# Forcing joint3="down" is tighter than the free-wrist annulus but still reaches
# almost the full L1+L2 span at grasp height.  The grasp limit for a 40 mm ball
# is 625.60 mm; 625 mm is the largest round boundary that passes a full-circle
# sweep for both grippers.  The shared-height hover is more restrictive
# (507.54 mm), so far picks use DOWN_HOVER_RADIUS_MM and approach diagonally
# with the tool still vertical.
PICK_PLANE_DOWN = PickPlane(max_radius=625.0)


def pick_plane_for(joint3: float | str) -> PickPlane:
    """Return the spawn annulus for a joint3 mode or numeric angle."""
    if isinstance(joint3, str) and joint3.strip().lower() == VERTICAL_JOINT3_MODE:
        return PICK_PLANE_DOWN
    return PICK_PLANE


# The 140x120 mm tray sits well inside both reach annuli.  Its corners were
# checked with joint3="auto" over a 5x5 grid and with joint3="down" over the
# full rectangle; randomized drop points stay further inside the tray.
DROP_ZONE = Zone(
    name="Drop zone", kind="drop",
    center_x=400.0, center_y=100.0,
    half_x=70.0, half_y=60.0,
    surface_z=40.0, color="tab:green", rim_height=25.0,
)

PickSurface = PickPlane | Zone


@dataclass(frozen=True)
class Waypoint:
    """One of the ten poses in the pick-and-place sequence."""

    name: str
    angles: ra.JointAngles
    opening: float
    target: ra.CartesianPoint | None
    ball_phase: str
    dwell_s: float = SERVO_DWELL_S


@dataclass(frozen=True)
class Frame:
    """One animated frame.  ``pose`` is set only on waypoint arrival."""

    angles: ra.JointAngles
    opening: float
    ball: ra.CartesianPoint
    pose: dict[str, float] | None = None
    ball_radius: float = BALL_RADIUS_MM


def hover_height(
    pick_zone: PickSurface = PICK_PLANE,
    drop_zone: Zone = DROP_ZONE,
    clearance: float = HOVER_CLEARANCE_MM,
) -> float:
    """Grasp-point height used for both hover poses."""
    return max(pick_zone.surface_z, drop_zone.surface_z) + clearance


def _tool_axis_hover_xy(
    grasp: ra.JointAngles,
    grasp_z: float,
    z_hover: float,
    min_radius: float = 0.0,
    config: ra.RobotConfig = ra.DEFAULT_CONFIG,
) -> tuple[float, float]:
    """Back off along the approach axis to the shared hover height.

    A free-wrist pose near maximum reach has a nearly horizontal tool axis.  A
    purely vertical descent would sweep the open fingers through the sphere.
    Moving the hover point backwards along that pose's own axis keeps the
    fingers outside the ball until the Close waypoint, while ``z_hover`` still
    obeys the shared-height rule.
    """
    if min_radius < 0.0:
        raise ValueError("min_radius cannot be negative")
    tool = ra.gripper_pose(
        grasp.theta_base, grasp.joint1, grasp.joint2, grasp.joint3,
        config=config, opening=0.0, gripper_roll=grasp.joint4,
    )
    axis = tool.axis
    grip = tool.grip_point
    if axis[2] < -1e-6:
        distance = (z_hover - grasp_z) / -axis[2]
        x = grip.x - axis[0] * distance
        y = grip.y - axis[1] * distance
    else:
        x, y = grip.x, grip.y
    radius = math.hypot(x, y)
    if radius < min_radius:
        if radius == 0.0:
            x, y = min_radius, 0.0
        else:
            scale = min_radius / radius
            x, y = x * scale, y * scale
    return x, y


def _down_hover_xy(
    x: float,
    y: float,
    max_radius: float = DOWN_HOVER_RADIUS_MM,
) -> tuple[float, float]:
    """Move a far vertical-tool hover inward along the same azimuth.

    At the shared hover height a straight-down wrist stops being limit-valid
    beyond about 507.54 mm.  The grasp is still solved at the exact target, so
    the eased joint interpolation travels diagonally inward-to-outward while
    ``joint1 + joint2 + joint3`` stays at -90 degrees.
    """
    x, y = float(x), float(y)
    radius = math.hypot(x, y)
    if radius <= max_radius or radius == 0.0:
        return x, y
    scale = max_radius / radius
    return x * scale, y * scale


def _random_rectangle(
    zone: Zone,
    generator: Any,
    inset: float = 0.0,
) -> tuple[float, float]:
    """Uniform XY sample inside a rectangular zone, with an optional rim inset."""
    low_x = zone.center_x - zone.half_x + inset
    high_x = zone.center_x + zone.half_x - inset
    low_y = zone.center_y - zone.half_y + inset
    high_y = zone.center_y + zone.half_y - inset
    if low_x > high_x or low_y > high_y:
        raise ValueError(f"inset {inset} is too large for zone {zone.name!r}.")
    return (generator.uniform(low_x, high_x),
            generator.uniform(low_y, high_y))


def random_ball_radius(rng: Any = None) -> float:
    """Uniform random sphere radius in millimetres."""
    generator = random if rng is None else rng
    return generator.uniform(BALL_RADIUS_MIN_MM, BALL_RADIUS_MAX_MM)


def random_drop_point(
    drop_zone: Zone = DROP_ZONE,
    *,
    rng: Any = None,
    inset: float = 0.0,
    ball_radius: float = BALL_RADIUS_MM,
    collision_margin: float = COLLISION_MARGIN_MM,
) -> tuple[float, float]:
    """Pick a random XY point with room for the ball inside the drop tray."""
    generator = random if rng is None else rng
    safe_inset = max(float(inset), float(ball_radius) + float(collision_margin))
    return _random_rectangle(drop_zone, generator, safe_inset)


def random_points(
    pick_zone: PickSurface = PICK_PLANE,
    drop_zone: Zone = DROP_ZONE,
    *,
    rng: Any = None,
    inset: float = 0.0,
    ball_radius: float = BALL_RADIUS_MM,
    collision_margin: float = COLLISION_MARGIN_MM,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Pick a random XY point on the open plane and inside the drop tray.

    ``rng`` is any object with ``uniform(a, b)`` (a seeded ``random.Random``
    for tests, or the ``random`` module by default).  The ball radius is folded
    into both insets so the sphere clears the base platform and stays inside
    the tray.
    """
    generator = random if rng is None else rng
    if isinstance(pick_zone, PickPlane):
        pick = pick_zone.sample(generator, ball_radius, collision_margin)
    else:
        pick = _random_rectangle(pick_zone, generator)
    drop = random_drop_point(
        drop_zone, rng=generator, inset=inset,
        ball_radius=ball_radius, collision_margin=collision_margin,
    )
    return pick, drop


def pose_from_waypoint(waypoint: Waypoint) -> dict[str, float]:
    """The six joint keys written to robot_state.json for a waypoint."""
    return {
        "base": waypoint.angles.theta_base,
        "joint1": waypoint.angles.joint1,
        "joint2": waypoint.angles.joint2,
        "joint3": waypoint.angles.joint3,
        "gripper_roll": waypoint.angles.joint4,
        "gripper": float(waypoint.opening),
    }


def ball_position(
    phase: str,
    pick_point: ra.CartesianPoint,
    drop_point: ra.CartesianPoint,
    angles: ra.JointAngles,
    opening: float,
    fk: FK,
) -> ra.CartesianPoint:
    """Where the ball marker sits for one frame."""
    if phase == BALL_AT_PICK:
        return pick_point
    if phase == BALL_AT_DROP:
        return drop_point
    if phase == BALL_ATTACHED:
        return fk(angles, opening)
    raise ValueError(f"Unknown ball phase {phase!r}.")


def build_sequence(
    spawn: tuple[float, float],
    drop: tuple[float, float],
    *,
    ik: IK,
    home_angles: ra.JointAngles,
    pick_zone: PickSurface = PICK_PLANE,
    drop_zone: Zone = DROP_ZONE,
    home_opening: float = HOME_OPENING,
    ball_radius: float = BALL_RADIUS_MM,
    hover_clearance: float = HOVER_CLEARANCE_MM,
    joint3: float | str = JOINT3_MODE,
    joint2_up: bool = JOINT2_UP,
    roll: float | str = WORLD_ROLL_MODE,
    opening_open: float = GRIPPER_OPEN,
    opening_closed: float | None = None,
    dwell_s: float = SERVO_DWELL_S,
    config: ra.RobotConfig = ra.DEFAULT_CONFIG,
) -> tuple[Waypoint, ...]:
    """Build the ten waypoints: pick phase, then place phase, then home.

    ``roll="world"`` makes each zone choose and command a wrist twist that
    keeps its fingers world-aligned; a numeric roll keeps that explicit value.
    With ``joint3="auto"`` each zone prefers a straight-down wrist and only
    falls back to the free-wrist axis approach when the vertical pair is not
    limit-valid.  With ``joint3="down"`` the vertical wrist is mandatory; far
    picks hover at ``DOWN_HOVER_RADIUS_MM`` and descend diagonally to the exact
    grasp point while the tool stays vertical.
    """
    if isinstance(roll, str):
        if roll.strip().lower() != WORLD_ROLL_MODE:
            raise ValueError(
                f"Unknown roll mode {roll!r}; expected 'world' or a number."
            )
        world_roll = True
        roll_command = float(home_angles.joint4)
    else:
        world_roll = False
        roll_command = float(roll)

    if isinstance(pick_zone, PickPlane):
        spawn_x, spawn_y = pick_zone.clamp(
            *spawn, ball_radius, COLLISION_MARGIN_MM
        )
    else:
        spawn_x, spawn_y = pick_zone.clamp(*spawn)
    drop_x, drop_y = drop_zone.clamp(*drop)

    # Stop closing at first contact with the sphere, never at full closure.
    closed = (
        ra.closure_for_ball_radius(ball_radius, config=config)
        if opening_closed is None else float(opening_closed)
    )

    z_hover = hover_height(pick_zone, drop_zone, hover_clearance)
    pick_grasp_z = pick_zone.surface_z + ball_radius
    drop_grasp_z = drop_zone.surface_z + ball_radius
    if z_hover <= max(pick_grasp_z, drop_grasp_z):
        raise ValueError(
            "Hover height does not clear both surfaces; increase hover_clearance."
        )

    probe_roll = home_angles.joint4 if world_roll else roll_command

    def solve(
        x: float, y: float, z: float, mode: float | str,
        command_roll: float,
    ) -> ra.JointAngles | None:
        """Try one IK pose, rejecting unreachable or out-of-limit results."""
        try:
            angles = ik(
                x, y, z,
                joint2_up=joint2_up, joint3=mode,
                opening=opening_open, gripper_roll=command_roll,
            )
        except ValueError:
            return None
        if not ra.check_joint_limits(
            angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
            config, angles.joint4,
        ):
            return None
        return angles

    def resolve_zone(
        x: float,
        y: float,
        grasp_z: float,
        min_radius: float,
        current_roll: float,
    ) -> tuple[ra.JointAngles, ra.JointAngles, ra.CartesianPoint, float]:
        """Solve a hover/grasp pair, its roll command, and the hover target."""
        mode: float | str = joint3
        hover_xy = (x, y)
        hover_angles: ra.JointAngles | None = None
        grasp_angles: ra.JointAngles | None = None

        if joint3 == "auto":
            # A vertical wrist is the most intuitive approach.  Try it first
            # at both heights; the free-wrist fallback is only for points the
            # straight-down posture cannot reach (the outer annulus).
            down_hover = solve(x, y, z_hover, VERTICAL_JOINT3_MODE, probe_roll)
            down_grasp = solve(x, y, grasp_z, VERTICAL_JOINT3_MODE, probe_roll)
            if down_hover is not None and down_grasp is not None:
                mode = VERTICAL_JOINT3_MODE
                hover_angles, grasp_angles = down_hover, down_grasp

        if hover_angles is None or grasp_angles is None:
            mode = joint3
            grasp_angles = solve(x, y, grasp_z, mode, probe_roll)
            if grasp_angles is None:
                raise ValueError(
                    f"Target ({x:.1f}, {y:.1f}, {grasp_z:.1f}) mm is unreachable "
                    "by the configured IK."
                )
            if mode == "auto":
                hover_xy = _tool_axis_hover_xy(
                    grasp_angles, grasp_z, z_hover, min_radius, config
                )
            elif mode == VERTICAL_JOINT3_MODE:
                hover_xy = _down_hover_xy(x, y)
            else:
                hover_xy = (x, y)
            hover_angles = solve(
                hover_xy[0], hover_xy[1], z_hover, mode, probe_roll
            )
            if hover_angles is None:
                raise ValueError(
                    f"Hover point ({hover_xy[0]:.1f}, {hover_xy[1]:.1f}, "
                    f"{z_hover:.1f}) mm is unreachable by the configured IK."
                )

        command = (
            ra.world_aligned_roll(
                grasp_angles, home_angles=home_angles,
                current_roll=current_roll, config=config,
            )
            if world_roll else roll_command
        )
        hover = solve(hover_xy[0], hover_xy[1], z_hover, mode, command)
        grasp = solve(x, y, grasp_z, mode, command)
        if hover is None or grasp is None:
            raise ValueError(
                f"Commanded roll {command:.1f} deg made a pose unreachable."
            )
        return (
            hover, grasp,
            ra.CartesianPoint(hover_xy[0], hover_xy[1], z_hover),
            command,
        )

    pick_min_radius = (
        pick_zone.min_radius_for(ball_radius, COLLISION_MARGIN_MM)
        if isinstance(pick_zone, PickPlane) else 0.0
    )
    pick_hover, pick_grasp, pick_hover_pt, pick_roll = resolve_zone(
        spawn_x, spawn_y, pick_grasp_z, pick_min_radius, home_angles.joint4,
    )
    pick_grasp_pt = ra.CartesianPoint(spawn_x, spawn_y, pick_grasp_z)

    drop_hover, drop_grasp, drop_hover_pt, _drop_roll = resolve_zone(
        drop_x, drop_y, drop_grasp_z, 0.0, pick_roll,
    )
    drop_grasp_pt = ra.CartesianPoint(drop_x, drop_y, drop_grasp_z)

    def waypoint(
        name: str,
        angles: ra.JointAngles,
        opening: float,
        target: ra.CartesianPoint | None,
        phase: str,
    ) -> Waypoint:
        return Waypoint(name, angles, opening, target, phase, dwell_s)

    return (
        waypoint("Home", home_angles, home_opening, None, BALL_AT_PICK),
        waypoint("Hover-pick", pick_hover, opening_open, pick_hover_pt, BALL_AT_PICK),
        waypoint("Descend", pick_grasp, opening_open, pick_grasp_pt, BALL_AT_PICK),
        # Close/Open reuse the descend pose: only the tool setting changes.
        waypoint("Close", pick_grasp, closed, pick_grasp_pt, BALL_ATTACHED),
        waypoint("Lift", pick_hover, closed, pick_hover_pt, BALL_ATTACHED),
        waypoint("Hover-drop", drop_hover, closed, drop_hover_pt, BALL_ATTACHED),
        waypoint("Descend", drop_grasp, closed, drop_grasp_pt, BALL_ATTACHED),
        waypoint("Open", drop_grasp, opening_open, drop_grasp_pt, BALL_AT_DROP),
        waypoint("Lift", drop_hover, opening_open, drop_hover_pt, BALL_AT_DROP),
        waypoint("Home", home_angles, home_opening, None, BALL_AT_DROP),
    )


def build_frames(
    waypoints: tuple[Waypoint, ...] | list[Waypoint],
    spawn_point: ra.CartesianPoint,
    drop_point: ra.CartesianPoint,
    fk: FK,
    *,
    frames_per_move: int = ra.VIZ_ANIM_FRAMES,
    dwell_frames: int = 1,
    ball_radius: float = BALL_RADIUS_MM,
) -> tuple[Frame, ...]:
    """Expand waypoints into eased frames with one state write per waypoint."""
    waypoints = tuple(waypoints)
    if not waypoints:
        return ()
    if frames_per_move < 2:
        raise ValueError("frames_per_move must be at least 2.")
    if dwell_frames < 0:
        raise ValueError("dwell_frames cannot be negative.")

    def frame_for(wp: Waypoint, angles: ra.JointAngles, opening: float,
                  write: bool) -> Frame:
        ball = ball_position(wp.ball_phase, spawn_point, drop_point,
                             angles, opening, fk)
        return Frame(
            angles, opening, ball,
            pose_from_waypoint(wp) if write else None,
            ball_radius,
        )

    def hold(frame: Frame) -> Frame:
        """Dwell on a pose without repeating its one-shot state write."""
        return Frame(
            frame.angles, frame.opening, frame.ball, None, frame.ball_radius
        )

    frames: list[Frame] = [frame_for(waypoints[0], waypoints[0].angles,
                                     waypoints[0].opening, True)]
    frames.extend([hold(frames[0]) for _ in range(dwell_frames)])

    previous = waypoints[0]
    for wp in waypoints[1:]:
        poses = ra.interpolate_joints(previous.angles, wp.angles, frames_per_move)
        openings = ra.interpolate_opening(previous.opening, wp.opening, frames_per_move)
        # interpolate_joints repeats its start pose, so skip index 0.
        for angles, opening in zip(poses[1:], openings[1:]):
            frames.append(frame_for(wp, angles, opening, False))
        frames[-1] = frame_for(wp, wp.angles, wp.opening, True)
        frames.extend([hold(frames[-1]) for _ in range(dwell_frames)])
        previous = wp

    return tuple(frames)
