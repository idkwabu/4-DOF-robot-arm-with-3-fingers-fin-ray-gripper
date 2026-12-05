# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false
# pyright: reportOptionalCall=false
# pyright: reportOptionalIterable=false
# pyright: reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MOVEMENTS_DIR = REPO_ROOT / "movements"
for _path in (REPO_ROOT, MOVEMENTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import robot_arm as ra
from gui import robot_arm_gui as ragui
from gui.robot_arm_gui import RobotArmApp, _same_pose


class RobotArmFacadeTests(unittest.TestCase):
    def test_joint4_is_the_canonical_wrist_roll_field(self):
        angles = ra.JointAngles(0.0, 0.0, 0.0, 0.0, 135.0)

        self.assertEqual(angles.joint4, 135.0)
        self.assertEqual(angles.gripper_roll, 135.0)

    def test_default_geometry_matches_robot_dimensions(self):
        config = ra.DEFAULT_CONFIG
        self.assertEqual(
            (config.l0, config.l1, config.l2, config.l3, config.finger_length),
            (150.0, 400.0, 300.0, 312.31459, 91.974866),
        )
        self.assertAlmostEqual(ra.GRIP_DEPTH, 88.0214357317)
        self.assertAlmostEqual(ra.FINGER_BASE_RADIUS, 23.0, places=6)
        self.assertAlmostEqual(ra.tool_reach(config), 400.3360257317)
        straight = ra.forward_kinematics(0.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(straight.x, 1100.3360257317)
        self.assertAlmostEqual(straight.z, 150.0)
        self.assertEqual(
            ra.DEFAULT_CONFIG.joint_limits,
            {
                "base": (-180.0, 180.0),
                "joint1": (0.0, 180.0),
                "joint2": (-150.0, 150.0),
                "joint3": (-120.0, 120.0),
                "joint4": (-180.0, 180.0),
                "gripper_roll": (-180.0, 180.0),
                "gripper": (0.0, 1.0),
            },
        )

    def test_two_finger_gripper_is_symmetric_and_keeps_arm_dimensions(self):
        config = ra.RobotConfig(gripper_fingers=2)
        self.assertEqual(
            (config.l0, config.l1, config.l2, config.l3, config.finger_length),
            (150.0, 400.0, 300.0, 312.31459, 91.974866),
        )
        angles = ra.JointAngles(35.0, 60.0, -25.0, -60.0)
        pose = (angles.theta_base, angles.joint1, angles.joint2, angles.joint3)
        two_finger_pose = ra.gripper_pose(*pose, config=config)
        three_finger_point = ra.forward_kinematics(
            angles.theta_base, angles.joint1, angles.joint2, angles.joint3
        )
        self.assertEqual(len(two_finger_pose.finger_paths), 2)
        self.assertEqual(len(two_finger_pose.fingertips), 2)
        self.assertEqual(two_finger_pose.grip_point, three_finger_point)

        opened = ra.gripper_pose(*pose, config=config, opening=0.0)
        self.assertAlmostEqual(opened.spread, config.finger_opening_deg)

        closed = ra.gripper_pose(*pose, config=config, opening=1.0)
        self.assertAlmostEqual(closed.spread, 0.0)
        for tip in closed.fingertips:
            self.assertLess(math.dist(tip.coords(), closed.grip_point.coords()), 1e-9)

        path_a, path_b = two_finger_pose.finger_paths
        for point_a, point_b in zip(path_a, path_b):
            midpoint_offset = tuple(
                point_a.coords()[i] + point_b.coords()[i]
                - 2.0 * two_finger_pose.gripper_mount.coords()[i]
                for i in range(3)
            )
            cross = (
                two_finger_pose.axis[1] * midpoint_offset[2]
                - two_finger_pose.axis[2] * midpoint_offset[1],
                two_finger_pose.axis[2] * midpoint_offset[0]
                - two_finger_pose.axis[0] * midpoint_offset[2],
                two_finger_pose.axis[0] * midpoint_offset[1]
                - two_finger_pose.axis[1] * midpoint_offset[0],
            )
            self.assertLess(math.sqrt(sum(value * value for value in cross)), 1e-9)

    def test_base_platform_circle_is_visual_only(self):
        angles = ra.JointAngles(0.0, 45.0, -20.0, -60.0)
        grip_before = ra.forward_kinematics(
            angles.theta_base, angles.joint1, angles.joint2, angles.joint3
        )
        axis = Mock()

        points = ra.draw_robot(axis, angles)

        grip_after = ra.forward_kinematics(
            angles.theta_base, angles.joint1, angles.joint2, angles.joint3
        )
        self.assertEqual(grip_after, grip_before)
        disk = next(
            call for call in axis.plot_surface.call_args_list
            if call.kwargs.get("label") == "base platform (R=50 mm)"
        )
        xs, ys, zs = disk.args
        self.assertEqual(xs.shape, (64, 12))
        self.assertEqual(ys.shape, (64, 12))
        self.assertEqual(zs.shape, (64, 12))
        radii = [math.hypot(float(x), float(y)) for x, y in zip(xs.flat, ys.flat)]
        self.assertTrue(math.isclose(max(radii), 50.0))
        self.assertEqual(min(radii), 0.0)
        self.assertTrue((zs == 0.0).all())
        self.assertEqual(disk.kwargs["alpha"], 1.0)
        self.assertTrue(
            any(
                math.isclose(point.x, -50.0, abs_tol=1e-12)
                and math.isclose(point.y, 0.0, abs_tol=1e-12)
                and math.isclose(point.z, 0.0, abs_tol=1e-12)
                for point in points
            )
        )

    def test_arm_links_are_solid_capped_tubes(self):
        import matplotlib.pyplot as plt

        figure = plt.figure()
        axis = figure.add_subplot(111, projection="3d")
        view = ra.RobotView(axis)

        view.draw(ra.JointAngles(0.0, 45.0, -20.0, -60.0))

        self.assertIsInstance(view._link_tubes, Poly3DCollection)
        self.assertTrue(view._link_tubes.get_visible())
        self.assertEqual(view._link_tubes.get_alpha(), 1.0)
        self.assertEqual(
            len(view._link_tube_verts), 4 * (ra.LINK_TUBE_SIDES + 2)
        )
        self.assertFalse(view._chain.get_visible())
        plt.close(figure)

    def test_view_uses_equal_mm_scale_for_unequal_limits(self):
        import matplotlib.pyplot as plt

        figure = plt.figure()
        axis = figure.add_subplot(111, projection="3d")
        view = ra.RobotView(axis)
        limits = ((-1000.0, 1000.0), (-1000.0, 1000.0), (-150.0, 700.0))

        view.draw(ra.HOME_ANGLES, None, 0.0, limits)

        spans = [high - low for low, high in limits]
        aspect = axis.get_box_aspect()
        for span, axis_aspect in zip(spans, aspect):
            self.assertTrue(math.isclose(
                axis_aspect / aspect[0], span / spans[0], rel_tol=1e-9
            ))
        self.assertTrue(math.isinf(axis._focal_length))
        plt.close(figure)

    def test_facade_forwards_four_joint_kinematics(self):
        config = ra.RobotConfig(l0=55.0)
        arm = ra.RobotArm(config)
        pose = (30.0, 45.0, -40.0, -60.0)

        self.assertEqual(
            arm.forward_kinematics(*pose, opening=0.5),
            ra.forward_kinematics(*pose, config=config, opening=0.5),
        )
        self.assertEqual(
            arm.gripper_pose(*pose, opening=0.5),
            ra.gripper_pose(*pose, config=config, opening=0.5),
        )

        target = arm.forward_kinematics(*pose)
        self.assertEqual(
            arm.inverse_kinematics(
                target.x, target.y, target.z, joint3=-60.0
            ),
            ra.inverse_kinematics(
                target.x, target.y, target.z, config=config, joint3=-60.0
            ),
        )
        self.assertEqual(
            arm.is_reachable(target.x, target.y, target.z, joint3=-60.0),
            ra.is_reachable(
                target.x, target.y, target.z, config, math.radians(-60.0)
            ),
        )
        self.assertTrue(arm.check_joint_limits(*pose))

    def test_auto_joint3_preserves_requested_elbow_branch(self):
        target = ra.forward_kinematics(0.0, 30.0, 30.0, -60.0)
        expected = ra.inverse_kinematics(
            target.x, target.y, target.z, joint2_up=False, joint3=-60.0
        )

        result = ra.inverse_kinematics(
            target.x, target.y, target.z, joint2_up=False, joint3="auto"
        )

        self.assertEqual(result, expected)

    def test_auto_joint3_uses_direct_signed_base_yaw_for_target(self):
        target = ra.CartesianPoint(
            -812.2248514304025, -324.8667629845331, -95.55566192449189
        )

        result = ra.inverse_kinematics(target.x, target.y, target.z, joint3="auto")
        expected = ra.inverse_kinematics(target.x, target.y, target.z, joint3=-60.0)
        rebuilt = ra.forward_kinematics(
            result.theta_base, result.joint1, result.joint2, result.joint3
        )

        self.assertEqual(result, expected)
        self.assertTrue(
            ra.check_joint_limits(
                result.theta_base, result.joint1, result.joint2, result.joint3
            )
        )
        self.assertLess(math.dist(target.coords(), rebuilt.coords()), 0.1)

    def test_negative_y_targets_use_signed_base_yaw(self):
        target = ra.CartesianPoint(-300.0, -120.0, 150.0)
        for joint3 in (-60.0, "auto"):
            angles = ra.inverse_kinematics(
                target.x, target.y, target.z, joint3=joint3
            )
            rebuilt = ra.forward_kinematics(
                angles.theta_base, angles.joint1, angles.joint2,
                angles.joint3,
            )
            expected_yaw = math.degrees(math.atan2(target.y, target.x))
            self.assertAlmostEqual(angles.theta_base, expected_yaw)
            self.assertLess(
                math.dist(target.coords(), rebuilt.coords()), 0.1
            )

    def test_base_limits_include_signed_full_rotation(self):
        for base in (-180.0, -90.0, 0.0, 90.0, 180.0):
            self.assertTrue(
                ra.check_joint_limits(base, 90.0, 0.0, -60.0)
            )
        for base in (-180.001, 180.001):
            self.assertFalse(
                ra.check_joint_limits(base, 90.0, 0.0, -60.0)
            )

    def test_shoulder_and_wrist_limits_are_inclusive_and_enforced(self):
        for shoulder in (0.0, 90.0, 180.0):
            self.assertTrue(ra.check_joint_limits(0.0, shoulder, 0.0, 0.0))
        for wrist in (-120.0, 120.0):
            self.assertTrue(ra.check_joint_limits(0.0, 0.0, 0.0, wrist))
        self.assertFalse(ra.check_joint_limits(0.0, -0.001, 0.0, 0.0))
        self.assertFalse(ra.check_joint_limits(0.0, 180.001, 0.0, 0.0))
        self.assertFalse(ra.check_joint_limits(0.0, 0.0, 0.0, -120.001))
        self.assertFalse(ra.check_joint_limits(0.0, 0.0, 0.0, 120.001))

    def test_joint_limit_checks_reject_non_finite_angles(self):
        for joint_index in range(5):
            for value in (math.nan, math.inf, -math.inf):
                angles = [0.0] * 5
                angles[joint_index] = value
                with self.subTest(joint=joint_index, value=value):
                    self.assertFalse(ra.check_joint_limits(*angles))
                    with self.assertRaises(ValueError):
                        ra.requires_joint_limits(*angles)

    def test_roll_rotates_fingers_without_moving_the_grasp_point(self):
        angles = (35.0, 45.0, -20.0, -60.0)
        unrolled = ra.gripper_pose(*angles, gripper_roll=0.0)
        rolled = ra.gripper_pose(*angles, gripper_roll=90.0)

        self.assertEqual(unrolled.grip_point, rolled.grip_point)
        self.assertNotEqual(unrolled.fingertips, rolled.fingertips)
        self.assertEqual(rolled.gripper_roll, 90.0)

    def test_world_aligned_roll_keeps_a_finger_world_fixed(self):
        home = ra.JointAngles(90.0, 90.0, -60.0, -60.0, 0.0)
        target = ra.solve_ik_limited(400.0, 0.0, 40.0, joint3="down")
        roll = ra.world_aligned_roll(target, home_angles=home)
        rolled = ra.JointAngles(
            target.theta_base, target.joint1, target.joint2, target.joint3, roll
        )

        self.assertEqual(ra.world_aligned_roll(home, home_angles=home), 0.0)
        self.assertNotAlmostEqual(roll, 0.0, places=3)

        def finger_directions(angles):
            pose = ra.gripper_pose(
                angles.theta_base, angles.joint1, angles.joint2,
                angles.joint3, opening=0.0, gripper_roll=angles.joint4,
            )
            base = pose.gripper_mount.coords()
            directions = []
            for path in pose.finger_paths:
                point = path[0].coords()
                vector = tuple(point[i] - base[i] for i in range(3))
                length = math.sqrt(sum(value * value for value in vector))
                directions.append(tuple(value / length for value in vector))
            return directions

        home_direction = finger_directions(home)[0]
        alignments = [
            sum(a * b for a, b in zip(home_direction, direction))
            for direction in finger_directions(rolled)
        ]
        self.assertGreater(max(alignments), 0.99)

    def test_world_aligned_roll_uses_tripod_symmetry_and_shortest_path(self):
        home = ra.JointAngles(90.0, 90.0, -60.0, -60.0, 0.0)
        target = ra.solve_ik_limited(1060.0, 0.0, 40.0, joint3="auto")
        roll = ra.world_aligned_roll(target, home_angles=home)
        nearest = ra.world_aligned_roll(
            target, home_angles=home, current_roll=roll + 119.0
        )

        wrapped = math.degrees(math.atan2(
            math.sin(math.radians(nearest - roll - 120.0)),
            math.cos(math.radians(nearest - roll - 120.0)),
        ))
        self.assertAlmostEqual(wrapped, 0.0, places=6)
        self.assertTrue(-180.0 < roll <= 180.0)

    def test_zero_roll_follows_base_without_an_uncommanded_twist(self):
        # joint1 + joint2 + joint3 == -90 deg: the tool points straight down.
        # The old world-up reference collapsed here and snapped to world X.
        first = ra.gripper_pose(0.0, 30.0, 0.0, -120.0, gripper_roll=0.0)
        turned = ra.gripper_pose(90.0, 30.0, 0.0, -120.0, gripper_roll=0.0)

        self.assertEqual(first.gripper_roll, 0.0)
        self.assertEqual(turned.gripper_roll, 0.0)
        self.assertAlmostEqual(first.axis[2], -1.0, places=9)

        def relative_tips(pose):
            return tuple(
                (
                    tip.x - pose.grip_point.x,
                    tip.y - pose.grip_point.y,
                    tip.z - pose.grip_point.z,
                )
                for tip in pose.fingertips
            )

        rotated = tuple((-y, x, z) for x, y, z in relative_tips(first))
        for actual, expected in zip(relative_tips(turned), rotated):
            for got, want in zip(actual, expected):
                self.assertAlmostEqual(got, want, places=6)

    def test_zero_roll_basis_does_not_spin_when_the_tool_pitches(self):
        base = 35.0
        poses = (
            ra.gripper_pose(base, 30.0, 0.0, -120.0, gripper_roll=0.0),
            ra.gripper_pose(base, 60.0, 0.0, -90.0, gripper_roll=0.0),
        )

        def first_finger_radial(pose):
            start = pose.finger_paths[0][0]
            vector = (
                start.x - pose.gripper_mount.x,
                start.y - pose.gripper_mount.y,
                start.z - pose.gripper_mount.z,
            )
            norm = math.sqrt(sum(value * value for value in vector))
            return tuple(value / norm for value in vector)

        radians = math.radians(base)
        expected = (math.sin(radians), -math.cos(radians), 0.0)
        for pose in poses:
            for got, want in zip(first_finger_radial(pose), expected):
                self.assertAlmostEqual(got, want, places=9)

    def test_roll_limit_ik_preservation_and_shortest_path_interpolation(self):
        self.assertTrue(ra.check_joint_limits(0.0, 0.0, 0.0, 0.0, gripper_roll=180.0))
        self.assertFalse(ra.check_joint_limits(0.0, 0.0, 0.0, 0.0, gripper_roll=180.001))

        target = ra.forward_kinematics(45.0, 30.0, -30.0, -30.0)
        solved = ra.inverse_kinematics(
            target.x, target.y, target.z, joint3=-30.0, gripper_roll=135.0
        )
        self.assertEqual(solved.gripper_roll, 135.0)
        self.assertTrue(ra.check_joint_limits(
            solved.theta_base, solved.joint1, solved.joint2, solved.joint3,
            gripper_roll=solved.gripper_roll,
        ))

        frames = ra.interpolate_joints(
            ra.JointAngles(0.0, 0.0, 0.0, 0.0, 170.0),
            ra.JointAngles(0.0, 0.0, 0.0, 0.0, -170.0),
            frames=3,
        )
        self.assertEqual((frames[0].gripper_roll, frames[-1].gripper_roll), (170.0, -170.0))
        self.assertEqual(abs(frames[1].gripper_roll), 180.0)

    def test_base_interpolation_takes_the_shortest_way_round(self):
        frames = ra.interpolate_joints(
            ra.JointAngles(170.0, 0.0, 0.0, 0.0),
            ra.JointAngles(-170.0, 0.0, 0.0, 0.0),
            frames=5,
        )
        self.assertEqual(frames[0].theta_base, 170.0)
        self.assertEqual(frames[-1].theta_base, -170.0)
        self.assertTrue(all(abs(f.theta_base) >= 170.0 for f in frames))

    def test_animation_limits_include_the_base_without_wasting_space(self):
        angles = ra.JointAngles(45.0, 30.0, -20.0, -60.0)
        limits = ra.animation_limits((angles,), opening=1.0)

        self.assertEqual(len(limits), 3)
        self.assertTrue(all(lo <= 0.0 <= hi for lo, hi in limits))
        spans = [hi - lo for lo, hi in limits]
        self.assertTrue(all(math.isclose(s, spans[0]) for s in spans))
        self.assertTrue(any(not math.isclose(lo, -hi) for lo, hi in limits))

    def test_robot_view_draws_a_reusable_grid(self):
        captured = {}
        view = ra.RobotView.__new__(ra.RobotView)
        view._grid = SimpleNamespace(
            set_data_3d=lambda *arrays: captured.setdefault("arrays", arrays)
        )

        ra.RobotView._draw_grid(view, ((-100.0, 100.0),) * 3)

        xs, ys, zs = captured["arrays"]
        self.assertGreater(len(xs), 12)
        self.assertTrue(any(math.isnan(value) for value in xs))
        self.assertIn(0.0, xs)
        self.assertIn(0.0, ys)
        self.assertIn(0.0, zs)
        self.assertTrue(all(-100.0 <= value <= 100.0 or math.isnan(value)
                            for value in (*xs, *ys, *zs)))

    def test_robot_view_grid_planes_meet_at_the_origin(self):
        captured = {}
        view = ra.RobotView.__new__(ra.RobotView)
        view._grid = SimpleNamespace(
            set_data_3d=lambda *arrays: captured.setdefault("arrays", arrays)
        )

        ra.RobotView._draw_grid(
            view, ((-200.0, 100.0), (-50.0, 300.0), (-80.0, 120.0))
        )

        xs, ys, zs = captured["arrays"]
        points = [
            (x, y, z) for x, y, z in zip(xs, ys, zs)
            if not math.isnan(x)
        ]
        self.assertTrue(any(
            math.isclose(x, 0.0) and math.isclose(y, 0.0)
            for x, y, _ in points
        ))
        self.assertTrue(any(
            math.isclose(x, 0.0) and math.isclose(z, 0.0)
            for x, _, z in points
        ))
        self.assertTrue(any(
            math.isclose(y, 0.0) and math.isclose(z, 0.0)
            for _, y, z in points
        ))

    def test_robot_view_axis_guides_follow_limits(self):
        lines = []
        labels = []
        view = ra.RobotView.__new__(ra.RobotView)
        view._axis_guides = tuple(
            SimpleNamespace(
                set_data_3d=lambda *arrays, lines=lines: lines.append(arrays)
            )
            for _ in range(3)
        )
        view._axis_labels = tuple(
            SimpleNamespace(
                set_position=lambda position, labels=labels: labels.append(position)
            )
            for _ in range(3)
        )

        ra.RobotView._draw_axis_guides(view, ((-100.0, 100.0),) * 3)
        ra.RobotView._draw_axis_guides(view, ((-10.0, 10.0),) * 3)

        self.assertLess(lines[3][0][1], lines[0][0][1])
        self.assertTrue(
            all(-10.0 <= value <= 10.0 for arrays in lines[3:] for a in arrays
                for value in a)
        )
        self.assertTrue(
            all(-10.0 <= value <= 10.0 for position in labels[3:] for value in position)
        )
        for axis, position in enumerate(labels[3:]):
            for coordinate, value in enumerate(position):
                if coordinate != axis:
                    self.assertAlmostEqual(value, 0.0)

    def test_robot_view_grid_tick_labels_use_the_300_mm_scale(self):
        log = []
        view = ra.RobotView.__new__(ra.RobotView)

        class FakeText:
            def __init__(self, axis, index):
                self.axis = axis
                self.index = index

            def set_text(self, text):
                log.append((self.axis, self.index, "text", text))

            def set_position(self, position):
                log.append((self.axis, self.index, "position", position))

            def set_visible(self, visible):
                log.append((self.axis, self.index, "visible", visible))

        view._tick_labels = {
            axis: [
                FakeText(axis, index)
                for index in range(ra.RobotView._TICK_LABELS)
            ]
            for axis in ("x", "y", "z")
        }

        ra.RobotView._draw_grid_tick_labels(view, ((-700.0, 700.0),) * 3)
        first_texts = [
            entry[3] for entry in log if entry[0] == "x" and entry[2] == "text"
        ]

        log.clear()
        ra.RobotView._draw_grid_tick_labels(view, ((-100.0, 100.0),) * 3)
        zoomed_texts = [
            entry[3] for entry in log if entry[0] == "x" and entry[2] == "text"
        ]

        self.assertEqual(first_texts, ["-600", "-300", "0", "300", "600"])
        self.assertEqual(zoomed_texts, ["0"])

    def test_grid_uses_a_fixed_300_mm_scale_while_zooming(self):
        base_ticks = ra.RobotView._grid_ticks(-700.0, 700.0)
        zoomed_ticks = ra.RobotView._grid_ticks(-350.0, 350.0)
        close_ticks = ra.RobotView._grid_ticks(-150.0, 150.0)

        self.assertEqual(
            base_ticks, (-600.0, -300.0, 0.0, 300.0, 600.0)
        )
        self.assertEqual(zoomed_ticks, (-300.0, 0.0, 300.0))
        self.assertEqual(close_ticks, (0.0,))
        self.assertTrue(all(
            math.isclose(b - a, 300.0)
            for ticks in (base_ticks, zoomed_ticks)
            for a, b in zip(ticks, ticks[1:])
        ))

    def test_grid_span_rounds_axis_guides_to_300_mm(self):
        lines = []
        labels = []
        view = ra.RobotView.__new__(ra.RobotView)
        view._axis_guides = tuple(
            SimpleNamespace(
                set_data_3d=lambda *arrays, lines=lines: lines.append(arrays)
            )
            for _ in range(3)
        )
        view._axis_labels = tuple(
            SimpleNamespace(
                set_position=lambda position, labels=labels: labels.append(position)
            )
            for _ in range(3)
        )

        ra.RobotView._draw_axis_guides(view, ((-200.0, 200.0),) * 3, 1806.0)
        ra.RobotView._draw_axis_guides(view, ((-1000.0, 1000.0),) * 3, 1806.0)
        ra.RobotView._draw_axis_guides(view, ((-60.0, 60.0),) * 3, 1806.0)

        self.assertAlmostEqual(lines[0][0][1], 170.0)
        self.assertAlmostEqual(lines[3][0][1], 600.0)
        self.assertAlmostEqual(lines[6][0][1], 51.0)

    def test_axis_labels_use_true_3d_positions(self):
        labels = []

        class FakeText3D:
            def __init__(self, axis):
                self.axis = axis

            def set_position_3d(self, xyz):
                labels.append((self.axis, tuple(xyz)))

        view = ra.RobotView.__new__(ra.RobotView)
        view._axis_guides = tuple(
            SimpleNamespace(set_data_3d=lambda *arrays: None) for _ in range(3)
        )
        view._axis_labels = tuple(FakeText3D(axis) for axis in ("x", "y", "z"))

        ra.RobotView._draw_axis_guides(view, ((-100.0, 100.0),) * 3)

        positions = dict(labels)
        self.assertEqual(set(positions), {"x", "y", "z"})
        self.assertAlmostEqual(positions["x"][0], 72.8)
        self.assertAlmostEqual(positions["y"][1], 72.8)
        self.assertAlmostEqual(positions["z"][2], 72.8)
        self.assertEqual(positions["z"][:2], (0.0, 0.0))

    def test_grid_tick_labels_use_true_3d_positions(self):
        positions = []

        class FakeText3D:
            def __init__(self, axis, index):
                self.axis = axis
                self.index = index

            def set_text(self, text):
                pass

            def set_visible(self, visible):
                pass

            def set_position_3d(self, xyz):
                positions.append((self.axis, tuple(xyz)))

        view = ra.RobotView.__new__(ra.RobotView)
        view._tick_labels = {
            axis: [
                FakeText3D(axis, index)
                for index in range(ra.RobotView._TICK_LABELS)
            ]
            for axis in ("x", "y", "z")
        }

        ra.RobotView._draw_grid_tick_labels(view, ((-700.0, 700.0),) * 3)

        z_positions = [xyz for axis, xyz in positions if axis == "z"]
        self.assertEqual(len(z_positions), 5)
        self.assertEqual(
            [round(xyz[2], 6) for xyz in z_positions],
            [-600.0, -300.0, 0.0, 300.0, 600.0],
        )
        self.assertTrue(all(
            math.isclose(xyz[0], -700.0) and math.isclose(xyz[1], -700.0)
            for xyz in z_positions
        ))

    def test_grid_labels_show_the_300_mm_scale_nearest_the_origin(self):
        log = []
        view = ra.RobotView.__new__(ra.RobotView)

        class FakeText:
            def __init__(self, axis, index):
                self.axis = axis
                self.index = index

            def set_text(self, text):
                log.append((self.axis, self.index, text))

            def set_position(self, position):
                pass

            def set_visible(self, visible):
                pass

        view._tick_labels = {
            axis: [FakeText(axis, index) for index in range(ra.RobotView._TICK_LABELS)]
            for axis in ("x", "y", "z")
        }
        ra.RobotView._draw_grid_tick_labels(view, ((-10000.0, 10000.0),) * 3, 400.0)

        texts = [text for axis, _, text in log if axis == "x"]
        self.assertEqual(
            texts,
            ["-1500", "-1200", "-900", "-600", "-300", "0",
             "300", "600", "900", "1200", "1500"],
        )


class RobotArmGuiTests(unittest.TestCase):
    def test_roll_only_change_is_a_distinct_pose(self):
        start = ra.JointAngles(0.0, 0.0, 0.0, 0.0, 0.0)
        rolled = ra.JointAngles(0.0, 0.0, 0.0, 0.0, 90.0)

        self.assertFalse(_same_pose(start, rolled))
        self.assertTrue(_same_pose(start, start))

    def test_gui_draw_passes_unzoomed_span_to_the_renderer(self):
        limits = ragui.origin_centered_limits(
            ra.animation_limits((ra.HOME_ANGLES,), ra.DEFAULT_CONFIG, 1.0, None)
        )
        calls = []
        app = RobotArmApp.__new__(RobotArmApp)
        app.cfg = ra.DEFAULT_CONFIG
        app.base_view_limits = limits
        app._anim_base_limits = None
        app.viz_view = SimpleNamespace(draw=lambda *args: calls.append(args))
        app.canvas = SimpleNamespace(draw_idle=lambda: None)

        RobotArmApp._draw(app, ra.HOME_ANGLES, None, 1.0, limits)

        self.assertEqual(calls[0][4], ragui.span(limits))

    def test_visualized_pose_updates_all_joint_angle_fields(self):
        app = RobotArmApp.__new__(RobotArmApp)
        for name in ("v_base", "v_j1", "v_j2", "v_j3_ang", "v_roll_ang", "v_open_a"):
            setattr(app, name, Mock())
            getattr(app, name).var = Mock()
        app.viz_mode = Mock()
        app._toggle_viz = Mock()
        app.notebook = Mock()
        app.viz_tab_index = 4
        app._draw = Mock()

        angles = ra.JointAngles(15.0, 25.0, 35.0, -45.0)
        target = ra.CartesianPoint(1.0, 2.0, 3.0)
        app._goto_viz_angles(angles, 0.5, target)

        app.v_j3_ang.var.set.assert_called_once_with("-45.000")
        app.v_roll_ang.var.set.assert_called_once_with("0.000")
        app._draw.assert_called_once_with(angles, target, 0.5)

    def test_target_mode_keeps_xyz_field_contract(self):
        class Field:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

        app = RobotArmApp.__new__(RobotArmApp)
        app.cfg = ra.DEFAULT_CONFIG
        app.viz_mode = type("Mode", (), {"get": lambda self: "target"})()
        for name, value in {
            "v_x": "300", "v_y": "120", "v_z": "150",
            "v_j3": "auto", "v_open_t": "0.5",
            "v_roll_t": "", "v_mode": "up",
        }.items():
            setattr(app, name, Field(value))
        app._current_angles = ra.JointAngles(10.0, 20.0, 30.0, -40.0, 77.0)

        angles, target, opening = RobotArmApp._resolve_viz_pose(app)

        self.assertEqual((target.x, target.y, target.z), (300.0, 120.0, 150.0))
        self.assertEqual(opening, 0.5)
        self.assertEqual(angles.joint4, 77.0)

    def test_anim_step_jumps_to_the_frame_due_at_elapsed_time(self):
        frames = tuple(range(6))
        delays = []
        drawn = []
        app = SimpleNamespace(
            _anim_frames=frames,
            _anim_openings=tuple(float(i) for i in frames),
            _anim_stop_requested=False,
            _anim_start=0.0,
            _anim_tick=1,
            _anim_idx=0,
            _anim_job="old",
            _anim_target=None,
            _anim_limits=None,
            _draw=lambda *args: drawn.append(args),
            root=SimpleNamespace(after=lambda delay, callback: delays.append(delay) or "new"),
            viz_anim_btn=SimpleNamespace(configure=lambda **kwargs: None),
            viz_plot_btn=SimpleNamespace(configure=lambda **kwargs: None),
            _anim_finish=lambda: setattr(app, "_anim_job", None),
        )
        app._anim_step = lambda: RobotArmApp._anim_step(app)
        with patch.object(ragui.time, "perf_counter", side_effect=[0.05, 0.05]):
            RobotArmApp._anim_step(app)

        self.assertEqual([args[0] for args in drawn], [3])
        self.assertEqual(app._anim_idx, 4)
        self.assertEqual(app._anim_job, "new")
        self.assertEqual(len(delays), 1)
        self.assertAlmostEqual(delays[0], 14, delta=1)

    def test_slow_anim_step_finishes_instead_of_stretching_the_move(self):
        frames = tuple(range(6))
        drawn = []
        app = SimpleNamespace(
            _anim_frames=frames,
            _anim_openings=tuple(float(i) for i in frames),
            _anim_stop_requested=False,
            _anim_start=0.0,
            _anim_tick=1,
            _anim_idx=0,
            _anim_job="old",
            _anim_target=None,
            _anim_limits=None,
            _draw=lambda *args: drawn.append(args),
            root=SimpleNamespace(after=lambda delay, callback: self.fail("no more frames")),
            viz_anim_btn=SimpleNamespace(configure=lambda **kwargs: None),
            viz_plot_btn=SimpleNamespace(configure=lambda **kwargs: None),
            _anim_finish=lambda: setattr(app, "_anim_job", None),
        )
        app._anim_step = lambda: RobotArmApp._anim_step(app)
        with patch.object(ragui.time, "perf_counter", return_value=0.2):
            RobotArmApp._anim_step(app)

        self.assertEqual([args[0] for args in drawn], [5])
        self.assertEqual(app._anim_idx, 6)
        self.assertIsNone(app._anim_job)

    def test_gui_base_limits_are_centred_on_the_arm_origin(self):
        app = RobotArmApp.__new__(RobotArmApp)
        app.cfg = ra.DEFAULT_CONFIG

        limits = RobotArmApp._limits_for_pose(app, ra.HOME_ANGLES)

        self.assertTrue(all(
            math.isclose((low + high) / 2.0, 0.0) for low, high in limits
        ))
        self.assertTrue(all(low <= 0.0 <= high for low, high in limits))

    def make_zoom_app(self, limits):
        app = RobotArmApp.__new__(RobotArmApp)
        app.cfg = ra.DEFAULT_CONFIG
        app.view_limits = limits
        app.base_view_limits = limits
        app.zoom_factor = 1.0
        app._anim_base_limits = None
        app._anim_frames = ()
        app._current_angles = ra.HOME_ANGLES
        app._current_target = None
        app._current_opening = 0.0
        app.canvas = SimpleNamespace(draw_idle=lambda: None)
        draws = []
        app._draw = lambda *args, **kwargs: draws.append(app.view_limits)
        return app, draws

    def test_gui_zoom_is_anchored_at_the_arm_origin(self):
        limits = ragui.origin_centered_limits(
            ra.animation_limits((ra.HOME_ANGLES,), ra.DEFAULT_CONFIG, 1.0, None)
        )
        app, draws = self.make_zoom_app(limits)

        app._zoom(ragui.ZOOM_IN_FACTOR)

        self.assertLess(
            app.view_limits[0][1] - app.view_limits[0][0],
            limits[0][1] - limits[0][0],
        )
        self.assertTrue(all(low <= 0.0 <= high for low, high in app.view_limits))
        self.assertTrue(all(
            math.isclose((low + high) / 2.0, 0.0)
            for low, high in app.view_limits
        ))
        self.assertEqual(draws[-1], app.view_limits)

    def test_gui_fit_view_restores_the_base_box(self):
        limits = ragui.origin_centered_limits(
            ra.animation_limits((ra.HOME_ANGLES,), ra.DEFAULT_CONFIG, 1.0, None)
        )
        app, draws = self.make_zoom_app(limits)

        app._zoom(ragui.ZOOM_IN_FACTOR)
        app._fit_view()

        self.assertEqual(app.view_limits, limits)
        self.assertEqual(app.zoom_factor, 1.0)
        self.assertEqual(draws[-1], limits)

    def test_gui_mouse_wheel_zooms_in_and_out(self):
        limits = ragui.origin_centered_limits(
            ra.animation_limits((ra.HOME_ANGLES,), ra.DEFAULT_CONFIG, 1.0, None)
        )
        app, draws = self.make_zoom_app(limits)

        app._on_mouse_wheel(SimpleNamespace(delta=120))
        self.assertLess(
            app.view_limits[0][1] - app.view_limits[0][0],
            limits[0][1] - limits[0][0],
        )
        app._on_mouse_wheel(SimpleNamespace(delta=-120))
        for (low, high), (base_low, base_high) in zip(app.view_limits, limits):
            self.assertAlmostEqual(low, base_low)
            self.assertAlmostEqual(high, base_high)
        self.assertEqual(len(draws), 2)


if __name__ == "__main__":
    unittest.main()
