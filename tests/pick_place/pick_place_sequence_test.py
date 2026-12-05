# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false
# pyright: reportOptionalCall=false
# pyright: reportOptionalIterable=false
# pyright: reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false
"""Pure pick-place sequence, mode and random-spawn tests."""

from __future__ import annotations

import unittest

from tests.pick_place.pick_place_test_support import *  # noqa: F401,F403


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
        self.assertAlmostEqual(PICK_PLANE_DOWN.max_radius, 625.0)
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
            for radius in (95.0, 400.0, PICK_PLANE_DOWN.max_radius):
                for degrees in range(0, 360, 5):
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
        pick = (PICK_PLANE_DOWN.max_radius, 0.0)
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
            math.hypot(sequence[2].target.x, sequence[2].target.y),
            PICK_PLANE_DOWN.max_radius,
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
        self.assertEqual(gui.reach_radius_for("down"), 625.0)
        self.assertTrue(gui.is_reachable_spawn(400.0, -100.0, PICK_PLANE_DOWN))
        self.assertFalse(gui.is_reachable_spawn(626.0, 0.0, PICK_PLANE_DOWN))

        figure = plt.figure()
        ax = figure.add_subplot(111)
        gui.draw_reachability_map(ax, outer_radius=625.0)
        labels = [text.get_text() for text in ax.texts]
        self.assertIn("625 mm reachable limit", labels)
        self.assertIn(625.0, ax.get_xticks())

        figure_3d = plt.figure()
        ax_3d = figure_3d.add_subplot(111, projection="3d")
        line, label = gui.draw_3d_reach_boundary(
            ax_3d, outer_radius=625.0
        )
        radii = [
            math.hypot(x, y)
            for x, y in zip(line.get_xdata(), line.get_ydata())
        ]
        self.assertAlmostEqual(min(radii), 625.0, places=3)
        self.assertEqual(label.get_text(), "625 mm reach")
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
