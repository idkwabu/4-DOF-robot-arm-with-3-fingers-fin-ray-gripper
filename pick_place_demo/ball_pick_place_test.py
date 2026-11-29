"""Tests for the ball pick-and-place plan (pure logic + renderer helpers)."""

from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import matplotlib
import numpy as np

matplotlib.use("Agg")

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BASE_DIR))

from movements import pick_place as pp
from movements import robot_arm as ra
from movements.pick_place import (
    BALL_AT_DROP,
    BALL_AT_PICK,
    BALL_ATTACHED,
    BALL_RADIUS_MAX_MM,
    BALL_RADIUS_MIN_MM,
    BALL_RADIUS_MM,
    COLLISION_MARGIN_MM,
    DOWN_HOVER_RADIUS_MM,
    DROP_ZONE,
    HOME_OPENING,
    PICK_PLANE,
    PICK_PLANE_DOWN,
    Zone,
    ball_position,
    build_frames,
    build_sequence,
    hover_height,
    pose_from_waypoint,
    random_ball_radius,
    random_drop_point,
    random_points,
)

from pick_place_demo import ball_pick_place_demo as app
from pick_place_demo import pick_place_gui as gui

CONFIG = ra.DEFAULT_CONFIG
HOME_STATE = {
    "base": 90, "joint1": 90, "joint2": -60,
    "joint3": -60, "gripper_roll": 0,
}
HOME = ra.JointAngles(
    HOME_STATE["base"], HOME_STATE["joint1"], HOME_STATE["joint2"],
    HOME_STATE["joint3"], HOME_STATE["gripper_roll"],
)
EXPECTED_NAMES = [
    "Home", "Hover-pick", "Descend", "Close", "Lift",
    "Hover-drop", "Descend", "Open", "Lift", "Home",
]


def solve_ik(
    x, y, z,
    *,
    joint2_up=True,
    joint3="auto",
    opening=0.0,
    gripper_roll=0.0,
):
    """Real limit-aware IK; the implementation lives in robot_arm.py."""
    return ra.solve_ik_limited(
        x, y, z, config=CONFIG, joint2_up=joint2_up, joint3=joint3,
        opening=opening, gripper_roll=gripper_roll,
    )


def fake_ik(_x, _y, _z, **_kwargs):
    return HOME


def fk(angles, opening):
    return ra.forward_kinematics(
        angles.theta_base, angles.joint1, angles.joint2, angles.joint3,
        config=CONFIG, opening=opening, gripper_roll=angles.joint4,
    )


class ZoneAndHoverTests(unittest.TestCase):
    def test_hover_height_uses_max_surface_plus_clearance(self) -> None:
        self.assertAlmostEqual(hover_height(), 190.0)
        high_pick = Zone("p", "pick", 0, 0, 10, 10, 80.0)
        low_drop = Zone("d", "drop", 0, 0, 10, 10, 10.0)
        self.assertAlmostEqual(hover_height(high_pick, low_drop, 150.0), 230.0)
        self.assertAlmostEqual(hover_height(low_drop, high_pick, 150.0), 230.0)

    def test_pick_plane_clamps_to_reachable_disc(self) -> None:
        self.assertTrue(PICK_PLANE.contains(400.0, -100.0))
        self.assertTrue(PICK_PLANE.contains(PICK_PLANE.max_radius, 0.0))
        self.assertFalse(PICK_PLANE.contains(PICK_PLANE.max_radius + 1.0, 0.0))
        self.assertFalse(PICK_PLANE.contains(0.0, 0.0))
        clamped = PICK_PLANE.clamp(1200.0, -1200.0)
        self.assertAlmostEqual(math.hypot(*clamped), PICK_PLANE.max_radius)
        self.assertAlmostEqual(clamped[0] / clamped[1], -1.0)
        self.assertAlmostEqual(math.hypot(*PICK_PLANE.clamp(0.0, 0.0)), 50.0)
        self.assertAlmostEqual(
            math.hypot(*PICK_PLANE.clamp(0.0, 0.0, 40.0, COLLISION_MARGIN_MM)),
            ra.BASE_RADIUS_MM + 40.0 + COLLISION_MARGIN_MM,
        )
        self.assertEqual(
            DROP_ZONE.clamp(1000.0, -1000.0),
            (DROP_ZONE.center_x + DROP_ZONE.half_x,
             DROP_ZONE.center_y - DROP_ZONE.half_y),
        )

    def test_default_surfaces_are_reachable(self) -> None:
        z_hover = hover_height()
        grasp_z = DROP_ZONE.surface_z + BALL_RADIUS_MM
        for fx in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for fy in (-1.0, -0.5, 0.0, 0.5, 1.0):
                x = DROP_ZONE.center_x + fx * DROP_ZONE.half_x
                y = DROP_ZONE.center_y + fy * DROP_ZONE.half_y
                for z in (grasp_z, z_hover):
                    angles = solve_ik(x, y, z)
                    point = fk(angles, 0.0)
                    self.assertLess(math.dist((x, y, z), point.coords()), 0.2)
        for radius in (PICK_PLANE.min_radius, 300.0, PICK_PLANE.max_radius):
            for degrees in range(0, 360, 45):
                x = radius * math.cos(math.radians(degrees))
                y = radius * math.sin(math.radians(degrees))
                for z in (PICK_PLANE.surface_z + BALL_RADIUS_MM, z_hover):
                    angles = solve_ik(x, y, z)
                    point = fk(angles, 0.0)
                    self.assertLess(math.dist((x, y, z), point.coords()), 0.2)


class Joint3ModeTests(unittest.TestCase):
    def test_down_mode_has_a_smaller_safe_annulus(self) -> None:
        self.assertEqual(gui.JOINT3_MODES, ("auto", "down"))
        self.assertIs(pp.pick_plane_for("auto"), PICK_PLANE)
        self.assertIs(pp.pick_plane_for("down"), PICK_PLANE_DOWN)
        self.assertIs(pp.pick_plane_for(-60.0), PICK_PLANE)
        self.assertAlmostEqual(PICK_PLANE.max_radius, 1060.0)
        self.assertAlmostEqual(PICK_PLANE_DOWN.max_radius, 620.0)
        self.assertAlmostEqual(DOWN_HOVER_RADIUS_MM, 500.0)
        self.assertAlmostEqual(
            PICK_PLANE_DOWN.min_radius_for(
                BALL_RADIUS_MAX_MM, COLLISION_MARGIN_MM
            ),
            95.0,
        )

    def test_down_mode_sequence_keeps_the_stem_vertical(self) -> None:
        for config in (CONFIG, ra.RobotConfig(gripper_fingers=2)):
            ik = gui.make_ik(config)
            for radius in (95.0, 400.0, 620.0):
                for degrees in (0, 90, 180, 270):
                    pick = (
                        radius * math.cos(math.radians(degrees)),
                        radius * math.sin(math.radians(degrees)),
                    )
                    sequence = build_sequence(
                        pick, (DROP_ZONE.center_x, DROP_ZONE.center_y),
                        ik=ik, home_angles=HOME, ball_radius=BALL_RADIUS_MAX_MM,
                        config=config, joint3="down",
                        pick_zone=PICK_PLANE_DOWN,
                    )
                    self.assertEqual(len(sequence), 10)
                    for waypoint in sequence:
                        if waypoint.name == "Home":
                            continue
                        total = (
                            waypoint.angles.joint1
                            + waypoint.angles.joint2
                            + waypoint.angles.joint3
                        )
                        self.assertAlmostEqual(
                            total, -90.0, places=6,
                            msg=f"{config.gripper_fingers}f {radius} {degrees}",
                        )

    def test_far_down_pick_hovers_inward_but_grasps_the_exact_point(self) -> None:
        config = ra.RobotConfig(gripper_fingers=2)
        ik = gui.make_ik(config)
        pick = (620.0, 0.0)
        drop = (DROP_ZONE.center_x, DROP_ZONE.center_y)

        sequence = build_sequence(
            pick, drop,
            ik=ik, home_angles=HOME, ball_radius=BALL_RADIUS_MAX_MM,
            config=config, joint3="down", pick_zone=PICK_PLANE_DOWN,
        )

        self.assertAlmostEqual(
            math.hypot(sequence[1].target.x, sequence[1].target.y),
            DOWN_HOVER_RADIUS_MM,
        )
        self.assertAlmostEqual(
            math.hypot(sequence[2].target.x, sequence[2].target.y), 620.0
        )
        for angles in ra.interpolate_joints(
            sequence[1].angles, sequence[2].angles, 30
        ):
            self.assertAlmostEqual(
                angles.joint1 + angles.joint2 + angles.joint3,
                -90.0, places=6,
            )

    def test_map_and_boundary_helpers_use_the_selected_radius(self) -> None:
        import matplotlib.pyplot as plt

        self.assertEqual(gui.reach_radius_for("auto"), 1060.0)
        self.assertEqual(gui.reach_radius_for("down"), 620.0)
        self.assertTrue(gui.is_reachable_spawn(400.0, -100.0, PICK_PLANE_DOWN))
        self.assertFalse(gui.is_reachable_spawn(621.0, 0.0, PICK_PLANE_DOWN))

        figure = plt.figure()
        ax = figure.add_subplot(111)
        gui.draw_reachability_map(ax, outer_radius=620.0)
        labels = [text.get_text() for text in ax.texts]
        self.assertIn("620 mm reachable limit", labels)
        self.assertIn(620.0, ax.get_xticks())

        figure_3d = plt.figure()
        ax_3d = figure_3d.add_subplot(111, projection="3d")
        line, label = gui.draw_3d_reach_boundary(
            ax_3d, outer_radius=620.0
        )
        radii = [
            math.hypot(x, y)
            for x, y in zip(line.get_xdata(), line.get_ydata())
        ]
        self.assertAlmostEqual(min(radii), 620.0, places=3)
        self.assertEqual(label.get_text(), "620 mm reach")
        plt.close(figure)
        plt.close(figure_3d)


class SequenceTests(unittest.TestCase):
    def test_sequence_has_ten_named_poses_and_phases(self) -> None:
        sequence = build_sequence(
            (410.0, -110.0), (405.0, 105.0),
            ik=fake_ik, home_angles=HOME,
        )
        closed = ra.closure_for_ball_radius(BALL_RADIUS_MM)
        self.assertEqual(len(sequence), 10)
        self.assertEqual([wp.name for wp in sequence], EXPECTED_NAMES)
        for actual, expected in zip(
            [wp.opening for wp in sequence],
            [0.5, 0.0, 0.0, closed, closed, closed, closed, 0.0, 0.0, 0.5],
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual([wp.angles.joint4 for wp in sequence], [0.0] * 10)
        self.assertEqual(
            [wp.ball_phase for wp in sequence],
            [BALL_AT_PICK, BALL_AT_PICK, BALL_AT_PICK,
             BALL_ATTACHED, BALL_ATTACHED, BALL_ATTACHED, BALL_ATTACHED,
             BALL_AT_DROP, BALL_AT_DROP, BALL_AT_DROP],
        )

    def test_gripper_changes_do_not_resolve_new_pose(self) -> None:
        sequence = build_sequence(
            (410.0, -110.0), (405.0, 105.0),
            ik=fake_ik, home_angles=HOME,
        )
        self.assertEqual(sequence[2].angles, sequence[3].angles)
        self.assertEqual(sequence[6].angles, sequence[7].angles)
        self.assertEqual(sequence[1].angles, sequence[4].angles)
        self.assertEqual(sequence[4].angles, sequence[8].angles)
        self.assertEqual(sequence[5].angles, sequence[8].angles)

    def test_sequence_targets_use_hover_formula_and_clamp_clicks(self) -> None:
        sequence = build_sequence(
            (9999.0, -9999.0), (-9999.0, 9999.0),
            ik=solve_ik, home_angles=HOME,
        )
        self.assertAlmostEqual(sequence[1].target.z, hover_height())
        self.assertAlmostEqual(sequence[5].target.z, hover_height())
        self.assertAlmostEqual(
            math.hypot(sequence[2].target.x, sequence[2].target.y),
            PICK_PLANE.max_radius,
        )
        self.assertAlmostEqual(
            sequence[2].target.z, PICK_PLANE.surface_z + BALL_RADIUS_MM
        )
        self.assertAlmostEqual(
            sequence[6].target.x, DROP_ZONE.center_x - DROP_ZONE.half_x
        )
        self.assertAlmostEqual(
            sequence[6].target.y, DROP_ZONE.center_y + DROP_ZONE.half_y
        )
        self.assertAlmostEqual(
            sequence[6].target.z, DROP_ZONE.surface_z + BALL_RADIUS_MM
        )

    def test_hover_point_backs_off_along_the_tool_axis(self) -> None:
        sequence = build_sequence(
            (PICK_PLANE.max_radius, 0.0), (400.0, 100.0),
            ik=solve_ik, home_angles=HOME,
        )
        hover = sequence[1].target
        grasp = sequence[2].target
        pose = ra.gripper_pose(
            sequence[2].angles.theta_base, sequence[2].angles.joint1,
            sequence[2].angles.joint2, sequence[2].angles.joint3,
            opening=0.0, gripper_roll=sequence[2].angles.joint4,
        )
        delta = (
            grasp.x - hover.x, grasp.y - hover.y, grasp.z - hover.z
        )
        length = math.sqrt(sum(value * value for value in delta))
        alignment = sum(
            value * axis for value, axis in zip(delta, pose.axis)
        ) / length

        self.assertAlmostEqual(hover.z, hover_height())
        self.assertLess(
            math.hypot(hover.x, hover.y), PICK_PLANE.max_radius
        )
        self.assertAlmostEqual(alignment, 1.0, places=5)
        self.assertNotAlmostEqual(
            sum((
                sequence[1].angles.joint1,
                sequence[1].angles.joint2,
                sequence[1].angles.joint3,
            )),
            ra.STEM_DOWN_ANGLE_DEG, delta=1.0,
        )

    def test_near_picks_keep_a_vertical_wrist_and_hover(self) -> None:
        for pick in ((400.0, 0.0), (0.0, 500.0)):
            sequence = build_sequence(
                pick, (400.0, 100.0), ik=solve_ik, home_angles=HOME,
            )
            for index in (1, 2):
                angles = sequence[index].angles
                self.assertAlmostEqual(
                    angles.joint1 + angles.joint2 + angles.joint3,
                    ra.STEM_DOWN_ANGLE_DEG, places=5,
                )
            self.assertAlmostEqual(sequence[1].target.x, pick[0])
            self.assertAlmostEqual(sequence[1].target.y, pick[1])

    def test_sequence_commands_world_aligned_wrist_roll(self) -> None:
        sequence = build_sequence(
            (400.0, 0.0), (400.0, 100.0),
            ik=solve_ik, home_angles=HOME,
        )
        pick_roll = ra.world_aligned_roll(
            sequence[2].angles, home_angles=HOME, current_roll=HOME.joint4,
        )
        drop_roll = ra.world_aligned_roll(
            sequence[6].angles, home_angles=HOME, current_roll=pick_roll,
        )
        self.assertNotAlmostEqual(pick_roll, 0.0, places=3)
        self.assertEqual(
            [wp.angles.joint4 for wp in sequence],
            [0.0, pick_roll, pick_roll, pick_roll, pick_roll,
             drop_roll, drop_roll, drop_roll, drop_roll, 0.0],
        )
        self.assertAlmostEqual(
            pose_from_waypoint(sequence[2])["gripper_roll"], pick_roll
        )

    def test_explicit_numeric_roll_disables_world_choice(self) -> None:
        sequence = build_sequence(
            (400.0, 0.0), (400.0, 100.0),
            ik=solve_ik, home_angles=HOME, roll=0.0,
        )
        self.assertEqual([wp.angles.joint4 for wp in sequence], [0.0] * 10)

    def test_frames_animate_the_commanded_roll(self) -> None:
        sequence = build_sequence(
            (400.0, 0.0), (400.0, 100.0),
            ik=solve_ik, home_angles=HOME,
        )
        spawn = ra.CartesianPoint(400.0, 0.0, BALL_RADIUS_MM)
        drop = ra.CartesianPoint(
            400.0, 100.0, DROP_ZONE.surface_z + BALL_RADIUS_MM
        )
        frames = build_frames(
            sequence, spawn, drop, fk, frames_per_move=10, dwell_frames=0
        )
        pick_roll = sequence[1].angles.joint4
        drop_roll = sequence[5].angles.joint4
        first_leg = [frame.angles.joint4 for frame in frames[1:10]]
        last_leg = [frame.angles.joint4 for frame in frames[-10:]]
        self.assertTrue(any(0.0 < roll < pick_roll for roll in first_leg))
        self.assertTrue(any(0.0 < roll < drop_roll for roll in last_leg))

    def test_sequence_uses_ball_radius_for_height_and_contact(self) -> None:
        radius = BALL_RADIUS_MAX_MM
        sequence = build_sequence(
            (300.0, -100.0), (400.0, 100.0),
            ik=solve_ik, home_angles=HOME, ball_radius=radius,
        )
        self.assertAlmostEqual(sequence[1].target.z, hover_height())
        self.assertAlmostEqual(sequence[2].target.z, radius)
        self.assertAlmostEqual(sequence[6].target.z, DROP_ZONE.surface_z + radius)
        self.assertAlmostEqual(
            sequence[3].opening, ra.closure_for_ball_radius(radius)
        )

    def test_maximum_reach_disc_is_limit_valid_all_around(self) -> None:
        for degrees in range(0, 360, 15):
            x = PICK_PLANE.max_radius * math.cos(math.radians(degrees))
            y = PICK_PLANE.max_radius * math.sin(math.radians(degrees))
            for z in (BALL_RADIUS_MAX_MM, hover_height()):
                angles = solve_ik(x, y, z)
                self.assertTrue(
                    ra.check_joint_limits(
                        angles.theta_base, angles.joint1, angles.joint2,
                        angles.joint3, CONFIG, angles.joint4,
                    ),
                    f"{degrees} deg, z={z:.0f} mm",
                )
                point = fk(angles, 0.0)
                self.assertLess(math.dist((x, y, z), point.coords()), 0.2)

    def test_all_real_sequence_poses_are_limit_valid(self) -> None:
        sequence = build_sequence(
            (400.0, -100.0), (400.0, 100.0),
            ik=solve_ik, home_angles=HOME,
        )
        for wp in sequence:
            angles = wp.angles
            self.assertTrue(
                ra.check_joint_limits(
                    angles.theta_base, angles.joint1, angles.joint2,
                    angles.joint3, CONFIG, angles.joint4,
                ),
                wp.name,
            )
            if wp.target is not None:
                self.assertLess(
                    math.dist(wp.target.coords(), fk(angles, wp.opening).coords()),
                    0.2,
                )

    def test_pose_from_waypoint_has_exactly_six_state_keys(self) -> None:
        sequence = build_sequence(
            (400.0, -100.0), (400.0, 100.0),
            ik=fake_ik, home_angles=HOME,
        )
        pose = pose_from_waypoint(sequence[3])
        self.assertEqual(
            set(pose),
            {"base", "joint1", "joint2", "joint3", "gripper_roll", "gripper"},
        )
        self.assertAlmostEqual(
            pose["gripper"], ra.closure_for_ball_radius(BALL_RADIUS_MM)
        )
        self.assertEqual(pose["gripper_roll"], HOME.joint4)


class RandomSpawnTests(unittest.TestCase):
    def test_random_points_stay_inside_pick_disc_and_drop_tray(self) -> None:
        rng = random.Random(1)
        for _ in range(50):
            pick, drop = random_points(rng=rng)
            self.assertTrue(PICK_PLANE.contains(*pick))
            self.assertTrue(DROP_ZONE.contains(*drop))

    def test_random_points_reproducible_with_same_seed(self) -> None:
        first = random_points(rng=random.Random(7))
        second = random_points(rng=random.Random(7))
        third = random_points(rng=random.Random(8))
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)

    def test_random_drop_point_stays_inside_tray(self) -> None:
        rng = random.Random(5)
        for _ in range(50):
            drop = random_drop_point(rng=rng)
            self.assertTrue(DROP_ZONE.contains(*drop))

    def test_random_points_respect_drop_inset(self) -> None:
        _, drop = random_points(rng=random.Random(3), inset=10.0)
        self.assertGreaterEqual(drop[0], DROP_ZONE.center_x - DROP_ZONE.half_x + 10.0)
        self.assertLessEqual(drop[0], DROP_ZONE.center_x + DROP_ZONE.half_x - 10.0)
        self.assertGreaterEqual(drop[1], DROP_ZONE.center_y - DROP_ZONE.half_y + 10.0)
        self.assertLessEqual(drop[1], DROP_ZONE.center_y + DROP_ZONE.half_y - 10.0)
        direct = random_drop_point(rng=random.Random(3), inset=10.0)
        self.assertTrue(DROP_ZONE.contains(*direct))

    def test_random_points_are_reachable(self) -> None:
        rng = random.Random(11)
        for _ in range(20):
            pick, drop = random_points(rng=rng)
            for x, y, z in (
                (pick[0], pick[1], PICK_PLANE.surface_z + BALL_RADIUS_MM),
                (pick[0], pick[1], hover_height()),
                (drop[0], drop[1], DROP_ZONE.surface_z + BALL_RADIUS_MM),
                (drop[0], drop[1], hover_height()),
            ):
                angles = solve_ik(x, y, z)
                self.assertTrue(ra.check_joint_limits(
                    angles.theta_base, angles.joint1, angles.joint2,
                    angles.joint3, CONFIG, angles.joint4,
                ))

    def test_random_ball_radius_bounds_and_seed(self) -> None:
        first = random_ball_radius(random.Random(7))
        second = random_ball_radius(random.Random(7))
        self.assertEqual(first, second)
        self.assertGreaterEqual(first, BALL_RADIUS_MIN_MM)
        self.assertLessEqual(first, BALL_RADIUS_MAX_MM)

    def test_random_points_clear_base_and_tray_for_large_ball(self) -> None:
        radius = BALL_RADIUS_MAX_MM
        rng = random.Random(13)
        for _ in range(30):
            pick, drop = random_points(
                rng=rng, inset=0.0,
                ball_radius=radius, collision_margin=COLLISION_MARGIN_MM,
            )
            self.assertGreaterEqual(
                math.hypot(*pick),
                ra.BASE_RADIUS_MM + radius + COLLISION_MARGIN_MM,
            )
            self.assertLessEqual(
                abs(drop[0] - DROP_ZONE.center_x),
                DROP_ZONE.half_x - radius - COLLISION_MARGIN_MM,
            )
            self.assertLessEqual(
                abs(drop[1] - DROP_ZONE.center_y),
                DROP_ZONE.half_y - radius - COLLISION_MARGIN_MM,
            )

    def test_ball_radius_has_one_source(self) -> None:
        self.assertEqual(BALL_RADIUS_MM, ra.BALL_RADIUS_MM)


class SpawnMapTests(unittest.TestCase):
    def test_map_uses_worst_case_ball_clearance(self) -> None:
        self.assertAlmostEqual(
            app.PICK_INNER_RADIUS_MM,
            ra.BASE_RADIUS_MM + BALL_RADIUS_MAX_MM + COLLISION_MARGIN_MM,
        )
        self.assertAlmostEqual(app.PICK_OUTER_RADIUS_MM, PICK_PLANE.max_radius)
        self.assertGreater(app.PICK_OUTER_RADIUS_MM, 1000.0)
        self.assertLess(app.PICK_OUTER_RADIUS_MM, 1074.05)
        self.assertGreater(app.MAP_LIMIT_MM, app.PICK_OUTER_RADIUS_MM)

    def test_reachable_spawn_accepts_any_coordinate_in_the_annulus(self) -> None:
        valid = (
            (412.7, -87.3), (-300.25, 300.5),
            (app.PICK_INNER_RADIUS_MM, 0.0),
            (app.PICK_OUTER_RADIUS_MM, 0.0),
        )
        for x, y in valid:
            self.assertTrue(app.is_reachable_spawn(x, y))
            for z in (BALL_RADIUS_MAX_MM, hover_height()):
                angles = solve_ik(x, y, z)
                self.assertTrue(ra.check_joint_limits(
                    angles.theta_base, angles.joint1, angles.joint2,
                    angles.joint3, CONFIG, angles.joint4,
                ))
        for x, y in (
            (0.0, 0.0), (94.0, 0.0),
            (app.PICK_OUTER_RADIUS_MM + 1.0, 0.0),
            (0.0, app.MAP_LIMIT_MM),
        ):
            self.assertFalse(app.is_reachable_spawn(x, y))

    def test_reachability_map_marks_the_selected_coordinate(self) -> None:
        import matplotlib.pyplot as plt

        figure = plt.figure()
        ax = figure.add_subplot(111)
        selected = (412.7, -87.3)
        marker = app.draw_reachability_map(ax, selected)

        self.assertEqual(len(ax.patches), 4)
        self.assertAlmostEqual(marker.get_xdata()[0], selected[0])
        self.assertAlmostEqual(marker.get_ydata()[0], selected[1])
        self.assertEqual(ax.get_xlim(), (-app.MAP_LIMIT_MM, app.MAP_LIMIT_MM))
        self.assertEqual(ax.get_ylim(), (-app.MAP_LIMIT_MM, app.MAP_LIMIT_MM))
        self.assertIn(-app.PICK_OUTER_RADIUS_MM, ax.get_xticks())
        self.assertIn(app.PICK_OUTER_RADIUS_MM, ax.get_xticks())
        labels = [text.get_text() for text in ax.texts]
        self.assertIn(
            f"{app.PICK_OUTER_RADIUS_MM:.0f} mm reachable limit", labels
        )
        self.assertIn("95 mm clearance", labels)
        self.assertIn(-app.PICK_OUTER_RADIUS_MM, ax.get_xticks())
        self.assertIn(-900.0, ax.get_xticks())
        self.assertIn(900.0, ax.get_xticks())
        plt.close(figure)


class View3DTests(unittest.TestCase):
    def test_3d_limits_expand_well_beyond_the_reach_boundary(self) -> None:
        self.assertGreater(
            app.VIEW_3D_LIMIT_MM, app.PICK_OUTER_RADIUS_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[0][0], -app.VIEW_3D_LIMIT_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[0][1], app.VIEW_3D_LIMIT_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[1][0], -app.VIEW_3D_LIMIT_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[1][1], app.VIEW_3D_LIMIT_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[2][0], app.VIEW_3D_Z_MIN_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[2][1], app.VIEW_3D_Z_MAX_MM
        )
        self.assertGreater(app.VIEW_3D_Z_MAX_MM, hover_height())
        ticks = ra.RobotView._grid_ticks(*app.VIEW_3D_LIMITS[0])
        self.assertIn(-600.0, ticks)
        self.assertIn(600.0, ticks)
        self.assertIn(900.0, ticks)

    def test_3d_limits_stay_fixed_between_poses(self) -> None:
        import matplotlib.pyplot as plt

        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        view = ra.RobotView(ax)
        view.draw(HOME, None, HOME_OPENING, app.VIEW_3D_LIMITS)
        far_angles = solve_ik(app.PICK_OUTER_RADIUS_MM, 0.0, hover_height())
        view.draw(far_angles, None, HOME_OPENING, app.VIEW_3D_LIMITS)

        self.assertEqual(ax.get_xlim(), (-app.VIEW_3D_LIMIT_MM,
                                         app.VIEW_3D_LIMIT_MM))
        self.assertEqual(ax.get_ylim(), (-app.VIEW_3D_LIMIT_MM,
                                         app.VIEW_3D_LIMIT_MM))
        self.assertEqual(ax.get_zlim(), (app.VIEW_3D_Z_MIN_MM,
                                         app.VIEW_3D_Z_MAX_MM))
        spans = [high - low for low, high in app.VIEW_3D_LIMITS]
        aspect = ax.get_box_aspect()
        for span, axis_aspect in zip(spans, aspect):
            self.assertAlmostEqual(
                axis_aspect / aspect[0], span / spans[0], places=9
            )
        plt.close(figure)

    def test_3d_reach_boundary_marks_the_outer_radius(self) -> None:
        import matplotlib.pyplot as plt

        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        line, label = app.draw_3d_reach_boundary(ax)
        radii = [
            math.hypot(x, y)
            for x, y in zip(line.get_xdata(), line.get_ydata())
        ]

        expected_label = f"{app.PICK_OUTER_RADIUS_MM:.0f} mm reach boundary"
        self.assertEqual(line.get_label(), expected_label)
        self.assertAlmostEqual(min(radii), app.PICK_OUTER_RADIUS_MM, places=3)
        self.assertAlmostEqual(max(radii), app.PICK_OUTER_RADIUS_MM, places=3)
        self.assertTrue(all(z == 0.0 for z in line.get_data_3d()[2]))
        self.assertEqual(
            label.get_text(), f"{app.PICK_OUTER_RADIUS_MM:.0f} mm reach"
        )
        plt.close(figure)

    def test_simulation_frame_is_wider_than_the_reach_boundary(self) -> None:
        import matplotlib.pyplot as plt

        self.assertGreater(app.SIM_FRAME_MM, app.PICK_OUTER_RADIUS_MM)
        self.assertLess(app.SIM_FRAME_MM, app.VIEW_3D_LIMIT_MM)

        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        line, label = app.draw_3d_simulation_frame(ax)

        self.assertEqual(line.get_label(), "simulation frame")
        self.assertAlmostEqual(max(abs(x) for x in line.get_xdata()),
                               app.SIM_FRAME_MM)
        self.assertAlmostEqual(max(abs(y) for y in line.get_ydata()),
                               app.SIM_FRAME_MM)
        self.assertEqual(
            label.get_text(), f"view +/-{app.VIEW_3D_LIMIT_MM:.0f} mm"
        )
        plt.close(figure)


class BallAndFrameTests(unittest.TestCase):
    def test_ball_position_phases(self) -> None:
        pick = ra.CartesianPoint(1.0, 2.0, 3.0)
        drop = ra.CartesianPoint(4.0, 5.0, 6.0)

        def attached_fk(_angles, _opening):
            return ra.CartesianPoint(9.0, 9.0, 9.0)

        self.assertEqual(
            ball_position(BALL_AT_PICK, pick, drop, HOME, 0.0, attached_fk), pick
        )
        self.assertEqual(
            ball_position(BALL_AT_DROP, pick, drop, HOME, 0.0, attached_fk), drop
        )
        self.assertEqual(
            ball_position(BALL_ATTACHED, pick, drop, HOME, 1.0, attached_fk),
            ra.CartesianPoint(9.0, 9.0, 9.0),
        )
        with self.assertRaises(ValueError):
            ball_position("bogus", pick, drop, HOME, 0.0, attached_fk)

    def test_frames_carry_requested_ball_radius(self) -> None:
        radius = 37.5
        sequence = build_sequence(
            (400.0, -100.0), (400.0, 100.0),
            ik=fake_ik, home_angles=HOME, ball_radius=radius,
        )
        spawn = ra.CartesianPoint(400.0, -100.0, radius)
        drop = ra.CartesianPoint(400.0, 100.0, DROP_ZONE.surface_z + radius)
        frames = build_frames(
            sequence, spawn, drop, fk, frames_per_move=4,
            dwell_frames=1, ball_radius=radius,
        )
        self.assertTrue(all(frame.ball_radius == radius for frame in frames))

    def test_build_frames_writes_once_per_waypoint_and_holds_dwell(self) -> None:
        sequence = build_sequence(
            (400.0, -100.0), (400.0, 100.0),
            ik=fake_ik, home_angles=HOME,
        )
        spawn = ra.CartesianPoint(
            400.0, -100.0, PICK_PLANE.surface_z + BALL_RADIUS_MM
        )
        drop = ra.CartesianPoint(
            400.0, 100.0, DROP_ZONE.surface_z + BALL_RADIUS_MM
        )
        frames = build_frames(
            sequence, spawn, drop, fk, frames_per_move=4, dwell_frames=2
        )
        self.assertEqual(len(frames), 1 + 2 + 9 * ((4 - 1) + 2))
        self.assertEqual(sum(frame.pose is not None for frame in frames), 10)
        self.assertTrue(all(frame.angles.joint4 == 0.0 for frame in frames))
        self.assertEqual(frames[0].pose, pose_from_waypoint(sequence[0]))
        self.assertEqual(frames[-1].ball, drop)
        self.assertIsNone(frames[-1].pose)
        last_write = [frame for frame in frames if frame.pose is not None][-1]
        self.assertEqual(last_write.pose, pose_from_waypoint(sequence[-1]))
        self.assertEqual(frames[0].ball_radius, BALL_RADIUS_MM)


class PhysicalCollisionTests(unittest.TestCase):
    def test_closure_stops_at_first_contact(self) -> None:
        for radius in (BALL_RADIUS_MIN_MM, BALL_RADIUS_MM, BALL_RADIUS_MAX_MM):
            closure = ra.closure_for_ball_radius(radius)
            contact = radius + ra.FINGER_RADIUS_MM
            self.assertAlmostEqual(ra.finger_clearance(closure), contact, places=3)
            self.assertLess(ra.finger_clearance(1.0), contact)

    def test_oversized_ball_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ra.closure_for_ball_radius(1000.0)

    def test_fingers_never_overlap_ball_across_sequence(self) -> None:
        for radius in (BALL_RADIUS_MIN_MM, BALL_RADIUS_MM, BALL_RADIUS_MAX_MM):
            sequence = build_sequence(
                (300.0, -100.0), (400.0, 100.0),
                ik=solve_ik, home_angles=HOME, ball_radius=radius,
            )
            spawn = ra.CartesianPoint(
                300.0, -100.0, PICK_PLANE.surface_z + radius
            )
            drop = ra.CartesianPoint(
                400.0, 100.0, DROP_ZONE.surface_z + radius
            )
            frames = build_frames(
                sequence, spawn, drop, fk, frames_per_move=12,
                dwell_frames=1, ball_radius=radius,
            )
            for frame in frames:
                distance = ra.min_finger_distance(
                    frame.angles, frame.opening, frame.ball, CONFIG
                )
                self.assertGreaterEqual(
                    distance,
                    frame.ball_radius + ra.FINGER_RADIUS_MM - 1e-3,
                )


    def test_fingers_clear_ball_from_maximum_reach_pick(self) -> None:
        for radius in (BALL_RADIUS_MIN_MM, BALL_RADIUS_MAX_MM):
            for degrees in range(0, 360, 90):
                pick = (
                    PICK_PLANE.max_radius * math.cos(math.radians(degrees)),
                    PICK_PLANE.max_radius * math.sin(math.radians(degrees)),
                )
                drop = (DROP_ZONE.center_x, DROP_ZONE.center_y)
                sequence = build_sequence(
                    pick, drop, ik=solve_ik, home_angles=HOME,
                    ball_radius=radius,
                )
                spawn = ra.CartesianPoint(
                    pick[0], pick[1], PICK_PLANE.surface_z + radius
                )
                drop_point = ra.CartesianPoint(
                    drop[0], drop[1], DROP_ZONE.surface_z + radius
                )
                frames = build_frames(
                    sequence, spawn, drop_point, fk, frames_per_move=8,
                    dwell_frames=1, ball_radius=radius,
                )
                for frame in frames:
                    distance = ra.min_finger_distance(
                        frame.angles, frame.opening, frame.ball, CONFIG
                    )
                    self.assertGreaterEqual(
                        distance,
                        frame.ball_radius + ra.FINGER_RADIUS_MM - 1e-3,
                        f"{degrees} deg, radius {radius:.0f} mm",
                    )


class RobotViewPickPlaceTests(unittest.TestCase):
    def test_robot_view_can_draw_zones_and_ball(self) -> None:
        import matplotlib.pyplot as plt

        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        view = ra.RobotView(ax, zones=(DROP_ZONE,))
        self.assertEqual(len(view._zone_labels), 1)
        self.assertIsInstance(view._ball, Poly3DCollection)
        self.assertFalse(view._ball.get_visible())

        centre = ra.CartesianPoint(400.0, -100.0, 30.0)
        view.draw_pick_place(ball=centre)
        self.assertTrue(view._ball.get_visible())
        points = np.asarray(
            [vertex for quad in view._ball_verts for vertex in quad]
        )
        self.assertEqual(points.shape, (len(view._unit_ball_verts) * 4, 3))
        for axis, value in enumerate((centre.x, centre.y, centre.z)):
            self.assertAlmostEqual(points[:, axis].min(),
                                   value - BALL_RADIUS_MM, places=4)
            self.assertAlmostEqual(points[:, axis].max(),
                                   value + BALL_RADIUS_MM, places=4)

        view.draw_pick_place(ball=None)
        self.assertFalse(view._ball.get_visible())
        view.draw(HOME, None, HOME_OPENING)
        plt.close(figure)

    def test_ball_scales_and_fingers_are_capsules(self) -> None:
        import matplotlib.pyplot as plt

        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        view = ra.RobotView(ax, zones=(DROP_ZONE,), ball_radius=20.0)

        centre = ra.CartesianPoint(400.0, -100.0, 40.0)
        view.draw_pick_place(ball=centre, ball_radius=40.0)
        points = np.asarray(
            [vertex for quad in view._ball_verts for vertex in quad]
        )
        for axis, value in enumerate((centre.x, centre.y, centre.z)):
            self.assertAlmostEqual(points[:, axis].min(), value - 40.0, places=4)
            self.assertAlmostEqual(points[:, axis].max(), value + 40.0, places=4)

        view.draw(HOME, None, HOME_OPENING)
        self.assertIsInstance(view._finger_tubes, Poly3DCollection)
        self.assertTrue(view._finger_tubes.get_visible())
        self.assertEqual(view._finger_tubes.get_alpha(), 1.0)
        finger_segments = ra.GRIPPER_FINGERS * ra.FINGER_PATH_SAMPLES
        palm_segments = 2 * ra.GRIPPER_FINGERS
        expected_segments = (finger_segments + palm_segments) * (
            ra.FINGER_TUBE_SIDES + 2
        )
        self.assertEqual(len(view._finger_tube_verts), expected_segments)
        self.assertFalse(view._finger_paths.get_visible())
        self.assertFalse(view._palm.get_visible())

        self.assertIsInstance(view._link_tubes, Poly3DCollection)
        self.assertTrue(view._link_tubes.get_visible())
        self.assertEqual(view._link_tubes.get_alpha(), 1.0)
        self.assertEqual(
            len(view._link_tube_verts), 4 * (ra.LINK_TUBE_SIDES + 2)
        )
        plt.close(figure)

    def test_guides_stay_translucent_while_hardware_is_opaque(self) -> None:
        axis = Mock()
        ra.RobotView(axis, zones=(DROP_ZONE,))

        base_call = next(
            call for call in axis.plot_surface.call_args_list
            if call.kwargs.get("label", "").startswith("base platform")
        )
        zone_call = next(
            call for call in axis.plot_surface.call_args_list
            if call.kwargs.get("label") == DROP_ZONE.name
        )
        self.assertEqual(base_call.kwargs["alpha"], 1.0)
        self.assertEqual(zone_call.kwargs["alpha"], 0.30)
        self.assertTrue(
            any(
                call.kwargs.get("alpha") == 0.35
                for call in axis.plot.call_args_list
            )
        )


class _FakeVar:
    def __init__(self, value=None) -> None:
        self.value = value

    def set(self, value) -> None:
        self.value = value

    def get(self):
        return self.value


class _FakeButton:
    def __init__(self) -> None:
        self.state = None

    def configure(self, **kwargs) -> None:
        if "state" in kwargs:
            self.state = kwargs["state"]


class _FakeTkRoot:
    def __init__(self) -> None:
        self.jobs: list = []
        self.delays: list = []
        self.cancelled: list = []

    def after(self, delay, callback):
        self.jobs.append(callback)
        self.delays.append(delay)
        return len(self.jobs)

    def after_cancel(self, job) -> None:
        self.cancelled.append(job)
        if 0 < job <= len(self.jobs):
            self.jobs[job - 1] = None


class SharedControllerTests(unittest.TestCase):
    def make_controller(self, config=CONFIG):
        root = _FakeTkRoot()
        map_figure, map_ax = gui.make_map_figure()
        view = SimpleNamespace(draw_pick_place=Mock())
        canvas = SimpleNamespace(draw_idle=Mock())
        run_btn = _FakeButton()
        stop_btn = _FakeButton()
        clear_btn = _FakeButton()
        controller = gui.PickPlaceController(
            root=root,
            config=config,
            view=view,
            canvas=canvas,
            map_ax=map_ax,
            map_canvas=SimpleNamespace(draw_idle=Mock()),
            run_btn=run_btn,
            stop_btn=stop_btn,
            clear_btn=clear_btn,
            status=_FakeVar(),
            mirror_var=_FakeVar(value=True),
            draw_pose=Mock(),
        )
        return controller, root, run_btn, stop_btn, clear_btn

    def test_map_click_previews_without_starting_or_scheduling(self) -> None:
        controller, root, run_btn, _, _ = self.make_controller()
        target = (412.7, -87.3)

        controller.select_spawn_point(*target)

        self.assertEqual(controller.spawn_xy, target)
        self.assertEqual(len(controller.waypoints), 10)
        self.assertEqual(len(controller.frames) > 0, True)
        self.assertEqual(run_btn.state, "normal")
        self.assertFalse(controller.running)
        self.assertEqual(root.jobs, [])

    def test_run_keeps_spawn_rerolls_and_writes_ten_six_key_poses(self) -> None:
        controller, root, _, stop_btn, _ = self.make_controller()
        controller.rng = random.Random(17)
        controller.select_spawn_point(412.7, -87.3)
        preview = (controller.drop_point, controller.ball_radius)
        writes = []

        def fake_write(pose, mirror):
            writes.append((dict(pose), mirror))
            return dict(pose)

        with patch.object(gui, "write_pose", side_effect=fake_write):
            controller.run()
            while controller.running and root.jobs:
                job = root.jobs.pop(0)
                if job is not None:
                    controller.after_fired()

        self.assertEqual(controller.spawn_xy, (412.7, -87.3))
        self.assertNotEqual((controller.drop_point, controller.ball_radius),
                            preview)
        self.assertFalse(controller.running)
        self.assertEqual(stop_btn.state, "disabled")
        self.assertEqual(len(writes), 10)
        expected_keys = {
            "base", "joint1", "joint2", "joint3", "gripper_roll", "gripper"
        }
        for pose, mirror in writes:
            self.assertEqual(set(pose), expected_keys)
            self.assertTrue(mirror)

    def test_stop_cancels_the_pending_frame(self) -> None:
        controller, root, _, stop_btn, _ = self.make_controller()
        controller.rng = random.Random(3)
        controller.select_spawn_point(400.0, -100.0)

        with patch.object(gui, "write_pose", side_effect=lambda pose, _: pose):
            controller.run()
            pending = controller.after_job
            controller.stop()

        self.assertEqual(root.cancelled, [pending])
        self.assertFalse(controller.running)
        self.assertEqual(stop_btn.state, "disabled")

    def test_switch_to_down_clears_an_unreachable_spawn(self) -> None:
        controller, _, run_btn, _, _ = self.make_controller()
        changed = []
        controller.on_reach_change = lambda mode, radius: changed.append(
            (mode, radius)
        )
        controller.select_spawn_point(900.0, 0.0)

        controller.set_joint3_mode("down")

        self.assertEqual(changed, [("down", 620.0)])
        self.assertIsNone(controller.spawn_xy)
        self.assertEqual(controller.run_btn.state, "disabled")
        self.assertIn("620 mm", controller.status.value)
        labels = [text.get_text() for text in controller.map_ax.texts]
        self.assertIn("620 mm reachable limit", labels)
        with self.assertRaises(ValueError):
            controller.set_joint3_mode("sideways")

    def test_down_mode_preview_and_run_keep_the_stem_vertical(self) -> None:
        controller, root, _, _, _ = self.make_controller()
        controller.rng = random.Random(23)
        controller.set_joint3_mode("down")
        controller.select_spawn_point(400.0, -100.0)

        self.assertEqual(controller.spawn_xy, (400.0, -100.0))
        self.assertEqual(len(controller.waypoints), 10)
        for waypoint in controller.waypoints:
            if waypoint.name == "Home":
                continue
            total = (
                waypoint.angles.joint1
                + waypoint.angles.joint2
                + waypoint.angles.joint3
            )
            self.assertAlmostEqual(total, -90.0, places=6)

        writes = []
        with patch.object(
            gui, "write_pose",
            side_effect=lambda pose, _mirror: writes.append(dict(pose)) or pose,
        ):
            controller.run()
            while controller.running and root.jobs:
                job = root.jobs.pop(0)
                if job is not None:
                    controller.after_fired()

        expected_keys = {
            "base", "joint1", "joint2", "joint3", "gripper_roll", "gripper"
        }
        self.assertEqual(len(writes), 10)
        for pose in writes:
            self.assertEqual(set(pose), expected_keys)

    def test_controller_binds_ik_and_fk_to_the_active_config(self) -> None:
        config = ra.RobotConfig(gripper_fingers=2)
        with patch.object(gui, "make_ik", wraps=gui.make_ik) as ik_spy, \
             patch.object(gui, "make_fk", wraps=gui.make_fk) as fk_spy:
            controller, _, _, _, _ = self.make_controller(config)

        ik_spy.assert_called_once_with(config)
        fk_spy.assert_called_once_with(config)
        self.assertIs(controller.cfg, config)

    def test_state_paths_use_the_project_root(self) -> None:
        self.assertEqual(gui.PROJECT_ROOT, PROJECT_ROOT)
        self.assertEqual(
            gui.STATE_FILE, PROJECT_ROOT / "mind" / "robot_state.json"
        )
        self.assertEqual(
            gui.ROOT_STATE_FILE, PROJECT_ROOT / "robot_state.json"
        )

    def test_animation_timing_uses_balanced_pacing(self) -> None:
        self.assertEqual(gui.PICK_PLACE_FRAMES_PER_MOVE, 24)
        self.assertEqual(gui.FAST_DWELL_FRAMES, 2)
        self.assertEqual(gui.SERVO_DWELL_FRAMES, 12)

    def test_animation_timing_follows_the_mirror_checkbox(self) -> None:
        controller, _, _, _, _ = self.make_controller()
        controller.mirror_var.set(False)
        self.assertEqual(
            controller._animation_timing(),
            (gui.PICK_PLACE_FRAMES_PER_MOVE, gui.FAST_DWELL_FRAMES),
        )
        controller.mirror_var.set(True)
        self.assertEqual(
            controller._animation_timing(),
            (gui.PICK_PLACE_FRAMES_PER_MOVE, gui.SERVO_DWELL_FRAMES),
        )
        self.assertGreater(gui.SERVO_DWELL_FRAMES, gui.FAST_DWELL_FRAMES)

    def test_fast_preview_keeps_one_write_per_waypoint(self) -> None:
        controller, _, _, _, _ = self.make_controller()
        controller.mirror_var.set(False)
        controller.select_spawn_point(400.0, -100.0)

        expected = (
            1 + 10 * gui.FAST_DWELL_FRAMES
            + 9 * (gui.PICK_PLACE_FRAMES_PER_MOVE - 1)
        )
        self.assertEqual(expected, 228)
        self.assertEqual(len(controller.frames), expected)
        self.assertEqual(
            sum(frame.pose is not None for frame in controller.frames), 10
        )

    def test_mirrored_preview_keeps_the_servo_dwell_frames(self) -> None:
        controller, _, _, _, _ = self.make_controller()
        controller.select_spawn_point(400.0, -100.0)

        expected = (
            1 + 10 * gui.SERVO_DWELL_FRAMES
            + 9 * (gui.PICK_PLACE_FRAMES_PER_MOVE - 1)
        )
        self.assertEqual(expected, 328)
        self.assertEqual(len(controller.frames), expected)

    def test_slow_redraw_does_not_add_a_full_frame_interval(self) -> None:
        controller, root, _, _, _ = self.make_controller()
        controller.select_spawn_point(400.0, -100.0)

        with patch.object(
            gui, "write_pose", side_effect=lambda pose, _mirror: pose
        ), patch.object(
            gui.time, "perf_counter", side_effect=[0.0, 0.05]
        ):
            controller.run()

        self.assertEqual(root.delays, [0])


class ActiveConfigTests(unittest.TestCase):
    def test_build_sequence_uses_the_active_config_for_closure(self) -> None:
        config = ra.RobotConfig(gripper_fingers=2)
        ik = gui.make_ik(config)

        with patch.object(ra, "closure_for_ball_radius",
                          wraps=ra.closure_for_ball_radius) as spy:
            sequence = build_sequence(
                (400.0, -100.0), (400.0, 100.0),
                ik=ik, home_angles=HOME, ball_radius=31.0, config=config,
            )

        self.assertIs(spy.call_args.kwargs["config"], config)
        self.assertAlmostEqual(
            sequence[3].opening,
            ra.closure_for_ball_radius(31.0, config=config),
        )

    def test_hover_backoff_uses_the_active_config(self) -> None:
        config = ra.RobotConfig(gripper_fingers=2)
        grasp = gui.make_ik(config)(
            PICK_PLANE.max_radius, 0.0, BALL_RADIUS_MAX_MM,
            gripper_roll=0.0,
        )

        with patch.object(ra, "gripper_pose", wraps=ra.gripper_pose) as spy:
            x, y = pp._tool_axis_hover_xy(
                grasp, BALL_RADIUS_MAX_MM, hover_height(), config=config
            )

        self.assertIs(spy.call_args.kwargs["config"], config)
        self.assertLess(math.hypot(x, y), PICK_PLANE.max_radius + 1e-6)

    def test_far_down_mode_keeps_fingers_clear_on_both_grippers(self) -> None:
        checks = 0
        for config in (CONFIG, ra.RobotConfig(gripper_fingers=2)):
            ik = gui.make_ik(config)
            fk = gui.make_fk(config)
            for radius in (BALL_RADIUS_MIN_MM, BALL_RADIUS_MAX_MM):
                for degrees in (0, 90, 180, 270):
                    pick = (
                        PICK_PLANE_DOWN.max_radius
                        * math.cos(math.radians(degrees)),
                        PICK_PLANE_DOWN.max_radius
                        * math.sin(math.radians(degrees)),
                    )
                    sequence = build_sequence(
                        pick, (DROP_ZONE.center_x, DROP_ZONE.center_y),
                        ik=ik, home_angles=HOME, ball_radius=radius,
                        config=config, joint3="down",
                        pick_zone=PICK_PLANE_DOWN,
                    )
                    spawn = ra.CartesianPoint(
                        pick[0], pick[1], PICK_PLANE_DOWN.surface_z + radius
                    )
                    drop = ra.CartesianPoint(
                        DROP_ZONE.center_x, DROP_ZONE.center_y,
                        DROP_ZONE.surface_z + radius,
                    )
                    frames = build_frames(
                        sequence, spawn, drop, fk, frames_per_move=7,
                        dwell_frames=1, ball_radius=radius,
                    )
                    for frame in frames:
                        distance = ra.min_finger_distance(
                            frame.angles, frame.opening, frame.ball, config
                        )
                        self.assertGreaterEqual(
                            distance,
                            frame.ball_radius + ra.FINGER_RADIUS_MM - 1e-3,
                            f"{config.gripper_fingers}f {degrees} deg "
                            f"{radius:.0f} mm",
                        )
                        checks += 1
        self.assertGreater(checks, 500)

    def test_two_finger_gripper_clears_the_ball_all_around_the_annulus(self) -> None:
        config = ra.RobotConfig(gripper_fingers=2)
        ik = gui.make_ik(config)
        fk = gui.make_fk(config)
        checks = 0
        for radius in (BALL_RADIUS_MIN_MM, BALL_RADIUS_MAX_MM):
            for degrees in (0, 90, 180, 270):
                pick = (
                    PICK_PLANE.max_radius * math.cos(math.radians(degrees)),
                    PICK_PLANE.max_radius * math.sin(math.radians(degrees)),
                )
                sequence = build_sequence(
                    pick, (DROP_ZONE.center_x, DROP_ZONE.center_y),
                    ik=ik, home_angles=HOME, ball_radius=radius, config=config,
                )
                spawn = ra.CartesianPoint(
                    pick[0], pick[1], PICK_PLANE.surface_z + radius
                )
                drop = ra.CartesianPoint(
                    DROP_ZONE.center_x, DROP_ZONE.center_y,
                    DROP_ZONE.surface_z + radius,
                )
                frames = build_frames(
                    sequence, spawn, drop, fk, frames_per_move=8,
                    dwell_frames=1, ball_radius=radius,
                )
                for frame in frames:
                    distance = ra.min_finger_distance(
                        frame.angles, frame.opening, frame.ball, config
                    )
                    self.assertGreaterEqual(
                        distance,
                        frame.ball_radius + ra.FINGER_RADIUS_MM - 1e-3,
                        f"{degrees} deg, radius {radius:.0f} mm",
                    )
                    checks += 1
        self.assertGreater(checks, 100)


if __name__ == "__main__":
    unittest.main()
