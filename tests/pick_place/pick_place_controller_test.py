# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false
# pyright: reportOptionalCall=false
# pyright: reportOptionalIterable=false
# pyright: reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false
"""Shared pick-place controller and active-config tests."""

from __future__ import annotations

import unittest

from tests.pick_place.pick_place_test_support import *  # noqa: F401,F403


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


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def set_ms(self, milliseconds: float) -> None:
        self.now = milliseconds / 1000.0


class SharedControllerTests(unittest.TestCase):
    def run_to_completion(self, controller, root) -> int:
        """Run a full sequence on a deterministic wall clock."""
        clock = _FakeClock()
        ticks = 0
        with patch.object(gui.time, "perf_counter", clock):
            controller.run()
            while controller.running and root.jobs:
                job = root.jobs.pop(0)
                root.delays.pop(0)
                ticks += 1
                clock.set_ms(ticks * ra.VIZ_ANIM_FRAME_MS)
                if job is not None:
                    controller.after_fired()
        return ticks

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

    def test_run_keeps_spawn_rerolls_and_writes_waypoint_and_live_poses(self) -> None:
        controller, root, _, stop_btn, _ = self.make_controller()
        controller.rng = random.Random(17)
        controller.select_spawn_point(412.7, -87.3)
        preview = (controller.drop_point, controller.ball_radius)
        writes = []

        def fake_write(pose, mirror):
            writes.append((dict(pose), mirror))
            return dict(pose)

        with patch.object(gui, "write_pose_state", side_effect=fake_write):
            ticks = self.run_to_completion(controller, root)

        self.assertEqual(ticks, len(controller.frames) - 1)

        self.assertEqual(controller.spawn_xy, (412.7, -87.3))
        self.assertNotEqual((controller.drop_point, controller.ball_radius),
                            preview)
        self.assertFalse(controller.running)
        self.assertEqual(stop_btn.state, "disabled")
        # Waypoint writes must still happen; live frames add throttled writes too.
        self.assertGreaterEqual(len(writes), 10)
        expected_keys = {
            "base", "joint1", "joint2", "joint3", "gripper_roll", "gripper"
        }
        for pose, mirror in writes:
            self.assertEqual(set(pose), expected_keys)
            self.assertTrue(mirror)
        # Every waypoint pose must have been written at least once.
        waypoint_poses = [gui.pose_from_angles(w.angles, w.opening) for w in controller.waypoints]
        written_poses = [pose for pose, _mirror in writes]
        for wp in waypoint_poses:
            self.assertTrue(any(w == wp for w in written_poses))

    def test_stop_cancels_the_pending_frame(self) -> None:
        controller, root, _, stop_btn, _ = self.make_controller()
        controller.rng = random.Random(3)
        controller.select_spawn_point(400.0, -100.0)

        with patch.object(gui, "write_pose_state", side_effect=lambda pose, _: pose):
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

        self.assertEqual(changed, [("down", 550.0)])
        self.assertIsNone(controller.spawn_xy)
        self.assertEqual(controller.run_btn.state, "disabled")
        self.assertIn("550 mm", controller.status.value)
        labels = [text.get_text() for text in controller.map_ax.texts]
        self.assertIn("550 mm reachable limit", labels)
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
            gui, "write_pose_state",
            side_effect=lambda pose, _mirror: writes.append(dict(pose)) or pose,
        ):
            self.run_to_completion(controller, root)

        expected_keys = {
            "base", "joint1", "joint2", "joint3", "gripper_roll", "gripper"
        }
        self.assertGreaterEqual(len(writes), 10)
        for pose in writes:
            self.assertEqual(set(pose), expected_keys)
        waypoint_poses = [gui.pose_from_angles(w.angles, w.opening) for w in controller.waypoints]
        for wp in waypoint_poses:
            self.assertTrue(any(w == wp for w in writes))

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

    def test_animation_timing_uses_shared_interpolation(self) -> None:
        self.assertEqual(gui.PICK_PLACE_FRAMES_PER_MOVE, ra.VIZ_ANIM_FRAMES)
        self.assertEqual(gui.PICK_PLACE_FRAMES_PER_MOVE, 60)
        self.assertEqual(gui.FAST_DWELL_FRAMES, 2)
        self.assertEqual(gui.MOTOR_DWELL_FRAMES, 12)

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
            (gui.PICK_PLACE_FRAMES_PER_MOVE, gui.MOTOR_DWELL_FRAMES),
        )
        self.assertGreater(gui.MOTOR_DWELL_FRAMES, gui.FAST_DWELL_FRAMES)

    def test_fast_preview_keeps_one_write_per_waypoint(self) -> None:
        controller, _, _, _, _ = self.make_controller()
        controller.mirror_var.set(False)
        controller.select_spawn_point(400.0, -100.0)

        expected = (
            1 + 10 * gui.FAST_DWELL_FRAMES
            + 9 * (gui.PICK_PLACE_FRAMES_PER_MOVE - 1)
        )
        self.assertEqual(expected, 552)
        self.assertEqual(len(controller.frames), expected)
        self.assertEqual(
            sum(frame.pose is not None for frame in controller.frames), 10
        )

    def test_mirrored_preview_keeps_the_motor_dwell_frames(self) -> None:
        controller, _, _, _, _ = self.make_controller()
        controller.select_spawn_point(400.0, -100.0)

        expected = (
            1 + 10 * gui.MOTOR_DWELL_FRAMES
            + 9 * (gui.PICK_PLACE_FRAMES_PER_MOVE - 1)
        )
        self.assertEqual(expected, 652)
        self.assertEqual(len(controller.frames), expected)

    def test_slow_redraw_skips_forward_but_keeps_waypoint_writes(self) -> None:
        controller, root, _, _, _ = self.make_controller()
        controller.select_spawn_point(400.0, -100.0)
        writes = []

        def fake_write(pose, mirror):
            writes.append((dict(pose), mirror))
            return dict(pose)

        # 0ms at run start, then 50ms when tick evaluates (skips ahead).
        times = iter([0.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
        def fake_perf():
            try:
                return next(times)
            except StopIteration:
                return 0.05
        with patch.object(controller, "draw_frame") as draw_spy, \
             patch.object(gui, "write_pose_state", side_effect=fake_write), \
             patch.object(gui.time, "perf_counter", side_effect=fake_perf):
            controller.run()

        self.assertEqual(draw_spy.call_count, 2)
        draw_spy.assert_called_with(controller.frames[3])
        self.assertEqual(controller.frame_index, 4)
        # First waypoint must be written; live-frame writes may also occur.
        self.assertGreaterEqual(len(writes), 1)
        waypoint_poses = [gui.pose_from_angles(w.angles, w.opening) for w in controller.waypoints]
        written_poses = [pose for pose, _ in writes]
        self.assertIn(waypoint_poses[0], written_poses)
        self.assertEqual(len(root.delays), 1)
        self.assertGreaterEqual(root.delays[0], 0)
        self.assertLess(root.delays[0], ra.VIZ_ANIM_FRAME_MS)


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
                for degrees in range(0, 360, 15):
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
            for degrees in range(0, 360, 15):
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
