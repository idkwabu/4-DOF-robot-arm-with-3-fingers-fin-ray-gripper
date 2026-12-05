# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false
# pyright: reportOptionalCall=false
# pyright: reportOptionalIterable=false
# pyright: reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false
import importlib.util
import math
import json
import queue
import runpy
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch


APP_PATH = Path(__file__).resolve().parents[1] / "Dum-E.py"
REPO_ROOT = APP_PATH.parent
for _path in (REPO_ROOT, REPO_ROOT / "mind", REPO_ROOT / "movements"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
import mind as brain
import robot_arm as movement_arm

SPEC = importlib.util.spec_from_file_location("dume_app", APP_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Could not load application module from {APP_PATH}")
dume = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = dume
SPEC.loader.exec_module(dume)


class DumERuntimeTests(unittest.TestCase):
    def test_gui_uses_shared_parser_and_recognizes_roll_commands(self):
        self.assertIs(dume.build_local_command, brain.build_local_command)
        command = dume.build_local_command("set gripper roll to 135")

        self.assertIsNotNone(command)
        self.assertEqual(command["gripper_roll"], 135)
        self.assertTrue(dume.is_valid_command(command))

    def test_joint4_is_canonical_and_recognized_by_the_parser(self):
        angles = dume.JointAngles(0.0, 0.0, 0.0, 0.0, 90.0)
        self.assertEqual(angles.joint4, 90.0)
        self.assertEqual(angles.gripper_roll, 90.0)

        for phrase in ("set joint4 to 90", "set joint 4 to 90", "wrist roll 90"):
            with self.subTest(phrase=phrase):
                command = dume.build_local_command(phrase)
                self.assertIsNotNone(command)
                self.assertEqual(command["gripper_roll"], 90)

    def test_bare_down_is_resolved_without_model_inference(self):
        command = dume.build_local_command("down")

        self.assertIsNotNone(command)
        self.assertEqual(command["action"], "tilt")
        self.assertEqual(command["direction"], "down")

    def test_roll_only_pose_change_is_detected(self):
        start = dume.JointAngles(0.0, 0.0, 0.0, 0.0, 0.0)
        rolled = dume.JointAngles(0.0, 0.0, 0.0, 0.0, 90.0)

        self.assertFalse(dume._same_pose(start, rolled))
        self.assertTrue(dume._same_pose(start, start))

    def test_base_interpolation_takes_the_shortest_way_round(self):
        frames = dume.interpolate_joints(
            dume.JointAngles(170.0, 0.0, 0.0, 0.0),
            dume.JointAngles(-170.0, 0.0, 0.0, 0.0),
            frames=5,
        )

        # Wrapping 190 deg to -170 deg is the same physical yaw; the arm must
        # not sweep the long way through 0 deg just because the numbers cross.
        self.assertEqual(frames[0].theta_base, 170.0)
        self.assertEqual(frames[-1].theta_base, -170.0)
        self.assertTrue(all(abs(f.theta_base) >= 170.0 for f in frames))

    def test_animation_limits_include_the_base_without_wasting_space(self):
        angles = dume.JointAngles(45.0, 30.0, -20.0, -60.0)
        limits = dume.animation_limits((angles,), 1.0, None)

        self.assertEqual(len(limits), 3)
        self.assertTrue(all(lo <= 0.0 <= hi for lo, hi in limits))
        spans = [hi - lo for lo, hi in limits]
        self.assertTrue(all(math.isclose(s, spans[0]) for s in spans))
        # A tight frame is not the old symmetric +/-span box.
        self.assertTrue(any(not math.isclose(lo, -hi) for lo, hi in limits))

    def test_robot_view_draws_a_reusable_grid(self):
        captured = {}
        view = dume.RobotView.__new__(dume.RobotView)
        view._GRID_LINES = 3
        view._grid = SimpleNamespace(
            set_data_3d=lambda *arrays: captured.setdefault("arrays", arrays)
        )

        dume.RobotView._draw_grid(
            view, ((-100.0, 100.0), (-100.0, 100.0), (-100.0, 100.0))
        )

        xs, ys, zs = captured["arrays"]
        self.assertGreater(len(xs), 12)
        self.assertTrue(any(math.isnan(value) for value in xs))
        # The three coordinate planes pass through the base at (0, 0, 0).
        self.assertIn(0.0, xs)
        self.assertIn(0.0, ys)
        self.assertIn(0.0, zs)
        self.assertTrue(all(-100.0 <= value <= 100.0 or math.isnan(value)
                            for value in (*xs, *ys, *zs)))

    def test_robot_view_grid_planes_meet_at_the_origin(self):
        captured = {}
        view = dume.RobotView.__new__(dume.RobotView)
        view._GRID_LINES = 3
        view._grid = SimpleNamespace(
            set_data_3d=lambda *arrays: captured.setdefault("arrays", arrays)
        )

        dume.RobotView._draw_grid(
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
        view = dume.RobotView.__new__(dume.RobotView)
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

        dume.RobotView._draw_axis_guides(view, ((-100.0, 100.0),) * 3)
        dume.RobotView._draw_axis_guides(view, ((-10.0, 10.0),) * 3)

        self.assertLess(lines[3][0][1], lines[0][0][1])
        self.assertTrue(
            all(-10.0 <= value <= 10.0 for arrays in lines[3:] for a in arrays
                for value in a)
        )
        self.assertTrue(
            all(-10.0 <= value <= 10.0 for position in labels[3:]
                for value in position)
        )
        for axis, position in enumerate(labels[3:]):
            for coordinate, value in enumerate(position):
                if coordinate != axis:
                    self.assertAlmostEqual(value, 0.0)

    def test_robot_view_axis_labels_use_true_3d_positions(self):
        labels = []

        class FakeText3D:
            def __init__(self, axis):
                self.axis = axis

            def set_position_3d(self, xyz):
                labels.append((self.axis, tuple(xyz)))

        view = dume.RobotView.__new__(dume.RobotView)
        view._axis_guides = tuple(
            SimpleNamespace(set_data_3d=lambda *arrays: None) for _ in range(3)
        )
        view._axis_labels = tuple(FakeText3D(axis) for axis in ("x", "y", "z"))

        dume.RobotView._draw_axis_guides(view, ((-100.0, 100.0),) * 3)

        positions = dict(labels)
        self.assertEqual(set(positions), {"x", "y", "z"})
        self.assertAlmostEqual(positions["x"][0], 72.8)
        self.assertAlmostEqual(positions["y"][1], 72.8)
        self.assertAlmostEqual(positions["z"][2], 72.8)
        self.assertEqual(positions["z"][:2], (0.0, 0.0))

    def test_robot_view_grid_tick_labels_use_the_300_mm_scale(self):
        log = []
        view = dume.RobotView.__new__(dume.RobotView)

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
                for index in range(dume.RobotView._TICK_LABELS)
            ]
            for axis in ("x", "y", "z")
        }

        dume.RobotView._draw_grid_tick_labels(view, ((-700.0, 700.0),) * 3)
        first_texts = [
            entry[3] for entry in log if entry[0] == "x" and entry[2] == "text"
        ]

        log.clear()
        dume.RobotView._draw_grid_tick_labels(view, ((-100.0, 100.0),) * 3)
        zoomed_texts = [
            entry[3] for entry in log if entry[0] == "x" and entry[2] == "text"
        ]

        self.assertEqual(first_texts, ["-600", "-300", "0", "300", "600"])
        self.assertEqual(zoomed_texts, ["0"])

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
        app._anim_step = lambda: dume.DumEApp._anim_step(app)
        with patch.object(dume.time, "perf_counter", side_effect=[0.05, 0.05]):
            dume.DumEApp._anim_step(app)

        self.assertEqual([args[0] for args in drawn], [3])
        self.assertEqual(app._anim_idx, 4)
        self.assertEqual(app._anim_job, "new")
        # Five intervals of 16 ms; frame 4 is due at 64 ms, now is 50 ms.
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
        app._anim_step = lambda: dume.DumEApp._anim_step(app)
        with patch.object(dume.time, "perf_counter", return_value=0.2):
            dume.DumEApp._anim_step(app)

        self.assertEqual([args[0] for args in drawn], [5])
        self.assertEqual(app._anim_idx, 6)
        self.assertIsNone(app._anim_job)

    def test_mode_controls_are_packed_above_visualization(self):
        app = dume.DumEApp.__new__(dume.DumEApp)
        app.viz_mode = type("Mode", (), {"get": lambda self: "target"})()
        app.cmd_frame = Mock()
        app.viz_ang = Mock()
        app.viz_tgt = Mock()
        app.cmd_buttons = Mock()
        app.viz_buttons = Mock()
        app.viz_panes = object()

        app._toggle_mode()

        app.viz_tgt.pack.assert_called_once_with(
            fill="x", pady=(4, 0), before=app.viz_panes
        )
        app.viz_buttons.pack.assert_called_once_with(side="left")

    def test_target_mode_keeps_xyz_field_contract(self):
        class Field:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

        app = dume.DumEApp.__new__(dume.DumEApp)
        app.viz_mode = type("Mode", (), {"get": lambda self: "target"})()
        app.cfg = dume.CONFIG
        for name, value in {
            "v_x": "300", "v_y": "120", "v_z": "150",
            "v_tgt_j3": "auto", "v_open_t": "0.5",
            "v_roll_t": "", "v_mode": "up",
        }.items():
            setattr(app, name, Field(value))
        app._angles = dume.JointAngles(45.0, 30.0, -20.0, -60.0, 42.0)

        angles, target, opening = dume.DumEApp._resolve_viz_pose(app)

        self.assertEqual((target.x, target.y, target.z), (300.0, 120.0, 150.0))
        self.assertEqual(opening, 0.5)
        self.assertEqual(angles.joint4, 42.0)

    def test_joint_limit_error_reports_only_the_invalid_joint_range(self):
        app = dume.DumEApp.__new__(dume.DumEApp)
        app.cfg = dume.CONFIG
        values = {
            "base": "0",
            "j1": "0",
            "j2": "0",
            "j3": "0",
            "j4": "181",
            "open": "1",
        }
        for field, value in values.items():
            setattr(app, f"v_{field}", SimpleNamespace(get=lambda v=value: v))

        with self.assertRaisesRegex(
            ValueError, r"joint4 181 is outside -180\.\.180"
        ):
            app._read_angles("v")

    def test_all_interfaces_use_the_shared_joint_limits(self):
        shared = dict(dume.JOINT_LIMITS)
        self.assertEqual(shared["base"], (-180.0, 180.0))
        self.assertEqual(shared["joint1"], (0.0, 180.0))
        self.assertEqual(shared["joint2"], (-150.0, 150.0))
        self.assertEqual(shared["joint3"], (-120.0, 120.0))
        self.assertEqual(shared["gripper_roll"], (-180.0, 180.0))
        self.assertEqual(shared["gripper"], (0.0, 1.0))
        self.assertEqual(brain.JOINT_RANGES, shared)
        self.assertEqual(dume.JOINT_RANGES, shared)
        self.assertEqual(movement_arm.JOINT_LIMITS, shared)
        self.assertEqual(
            (dume.CONFIG.l0, dume.CONFIG.l1, dume.CONFIG.l2,
             dume.CONFIG.l3, dume.CONFIG.finger_length),
            (movement_arm.DEFAULT_CONFIG.l0, movement_arm.DEFAULT_CONFIG.l1,
             movement_arm.DEFAULT_CONFIG.l2, movement_arm.DEFAULT_CONFIG.l3,
             movement_arm.DEFAULT_CONFIG.finger_length),
        )

    def test_kinematics_reject_invalid_opening_and_empty_verification(self):
        angles = dume.HOME_ANGLES
        self.assertEqual(
            dume.forward_kinematics(angles, opening=None),
            dume.forward_kinematics(angles),
        )
        for call in (
            lambda: dume.forward_kinematics(angles, opening=2.0),
            lambda: dume.inverse_kinematics(300.0, 0.0, 200.0, opening=2.0),
        ):
            with self.assertRaises(ValueError):
                call()
        with self.assertRaises(ValueError):
            dume.verify_fk_ik(samples=0)

    def test_visual_pose_state_writes_all_validated_joint_values(self):
        pose = {
            "base": -135.5,
            "joint1": 60,
            "joint2": -60.25,
            "joint3": -30,
            "gripper_roll": 135,
            "gripper": 0.755,
        }
        with tempfile.TemporaryDirectory() as directory:
            mind_state = Path(directory) / "mind" / "robot_state.json"
            root_state = Path(directory) / "robot_state.json"
            mind_state.parent.mkdir()
            with patch.object(dume, "STATE_FILE", mind_state), patch.object(
                dume, "ROOT_STATE_FILE", root_state
            ):
                dume.save_pose_state(pose)
            self.assertEqual(json.loads(mind_state.read_text(encoding="utf-8")), pose)
            self.assertEqual(json.loads(root_state.read_text(encoding="utf-8")), pose)

    def test_visual_pose_state_rejects_invalid_values_without_writing(self):
        pose = dume.DEFAULT_STATE.copy()
        pose["joint2"] = float("nan")
        with tempfile.TemporaryDirectory() as directory:
            mind_state = Path(directory) / "mind" / "robot_state.json"
            root_state = Path(directory) / "robot_state.json"
            with patch.object(dume, "STATE_FILE", mind_state), patch.object(
                dume, "ROOT_STATE_FILE", root_state
            ):
                with self.assertRaisesRegex(ValueError, "joint2"):
                    dume.save_pose_state(pose)
            self.assertFalse(mind_state.exists())
            self.assertFalse(root_state.exists())

    def test_ensure_state_file_creates_root_mirror_from_shared_state(self):
        pose = {
            "base": -45,
            "joint1": 45,
            "joint2": -80,
            "joint3": -35,
            "gripper_roll": 0,
            "gripper": 0.25,
        }
        with tempfile.TemporaryDirectory() as directory:
            mind_state = Path(directory) / "mind" / "robot_state.json"
            root_state = Path(directory) / "robot_state.json"
            mind_state.parent.mkdir()
            mind_state.write_text(json.dumps(pose), encoding="utf-8")
            with patch.object(dume, "STATE_FILE", mind_state), patch.object(
                dume, "ROOT_STATE_FILE", root_state
            ):
                loaded = dume.ensure_state_file()
            self.assertEqual(loaded, pose)
            self.assertEqual(json.loads(root_state.read_text(encoding="utf-8")), pose)

    def test_plot_and_animation_modes_persist_the_visualized_pose(self):
        calls = []
        angles = dume.HOME_ANGLES
        app = SimpleNamespace(
            _resolve_viz_pose=lambda: (angles, None, 0.25),
            _draw=lambda *args, **kwargs: calls.append("draw"),
            _persist_visual_pose=lambda *args, **kwargs: calls.append("persist"),
            _anim_job="job",
            viz_anim_btn=SimpleNamespace(configure=lambda **kwargs: None),
            viz_plot_btn=SimpleNamespace(configure=lambda **kwargs: None),
        )
        dume.DumEApp._do_viz_plot(app)
        dume.DumEApp._anim_finish(app)
        self.assertEqual(calls, ["persist", "draw"])

    def test_auto_ik_keeps_the_requested_elbow_branch(self):
        # Use a pose with two valid elbow branches.  The remembered home pose is
        # configurable, so it is not a stable branch-selection fixture.
        target = dume.forward_kinematics(
            dume.JointAngles(0.0, 90.0, 0.0, -60.0)
        )
        for branch, expected_sign in ((True, -1), (False, 1)):
            result = dume.inverse_kinematics(
                target.x, target.y, target.z, joint2_up=branch, joint3="auto"
            )
            _, delta = dume._forearm(
                math.radians(result.joint3), 1.0, dume.CONFIG
            )
            effective_elbow = math.radians(result.joint2) + delta
            self.assertEqual(math.copysign(1, effective_elbow), expected_sign)

    def test_auto_ik_uses_signed_base_yaw_for_reported_target(self):
        target = dume.CartesianPoint(
            -812.2248514304025, -324.8667629845331, -95.55566192449189
        )
        result = dume.inverse_kinematics(
            target.x, target.y, target.z, joint3="auto"
        )
        expected = dume.inverse_kinematics(
            target.x, target.y, target.z, joint3=-60.0
        )
        self.assertEqual(result, expected)
        self.assertAlmostEqual(
            result.theta_base, math.degrees(math.atan2(target.y, target.x))
        )

    def test_model_worker_serializes_and_replaces_stale_queued_requests(self):
        app = dume.DumEApp.__new__(dume.DumEApp)
        app.model_requests = queue.Queue(maxsize=dume.MODEL_REQUEST_QUEUE_SIZE)
        app.results = queue.Queue()
        started = threading.Event()
        release = threading.Event()
        active = 0
        maximum_active = 0
        seen = []
        lock = threading.Lock()

        def fake_model(prompt):
            nonlocal active, maximum_active
            with lock:
                active += 1
                maximum_active = max(maximum_active, active)
                seen.append(prompt)
            if prompt == "first":
                started.set()
                if not release.wait(5):
                    raise TimeoutError("test did not release the first request")
            with lock:
                active -= 1
            return {"prompt": prompt}

        with patch.object(dume, "ask_model", side_effect=fake_model):
            worker = threading.Thread(target=app._model_worker, daemon=True)
            worker.start()
            try:
                app._queue_model_request(1, "first")
                self.assertTrue(started.wait(2))
                app._queue_model_request(2, "stale")
                app._queue_model_request(3, "latest")
            finally:
                release.set()
                app.model_requests.put(None)
                worker.join(5)

        self.assertFalse(worker.is_alive())
        self.assertEqual(seen, ["first", "latest"])
        self.assertEqual(maximum_active, 1)
        self.assertEqual(
            [app.results.get_nowait(), app.results.get_nowait()],
            [(1, {"prompt": "first"}, None), (3, {"prompt": "latest"}, None)],
        )

    def test_gui_base_limits_are_centred_on_the_arm_origin(self):
        app = dume.DumEApp.__new__(dume.DumEApp)
        app.cfg = dume.CONFIG

        limits = dume.DumEApp._limits_for_pose(app, dume.HOME_ANGLES)

        self.assertTrue(all(
            math.isclose((low + high) / 2.0, 0.0) for low, high in limits
        ))
        self.assertTrue(all(low <= 0.0 <= high for low, high in limits))

    def make_zoom_app(self, limits):
        app = dume.DumEApp.__new__(dume.DumEApp)
        app.view_limits = limits
        app.base_view_limits = limits
        app.zoom_factor = 1.0
        app._anim_base_limits = None
        app._angles = dume.HOME_ANGLES
        app._opening = 1.0
        app.viz_canvas = SimpleNamespace(draw_idle=lambda: None)
        draws = []
        app._draw = lambda *args, **kwargs: draws.append(app.view_limits)
        return app, draws

    def test_gui_zoom_is_anchored_at_the_arm_origin(self):
        limits = dume.origin_centered_limits(
            dume.animation_limits((dume.HOME_ANGLES,), 1.0, None, dume.CONFIG)
        )
        app, draws = self.make_zoom_app(limits)

        app._zoom(dume.ZOOM_IN_FACTOR)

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

    def test_gui_draw_passes_unzoomed_span_to_the_renderer(self):
        limits = dume.origin_centered_limits(
            dume.animation_limits((dume.HOME_ANGLES,), 1.0, None, dume.CONFIG)
        )
        calls = []
        app = dume.DumEApp.__new__(dume.DumEApp)
        app.cfg = dume.CONFIG
        app.base_view_limits = limits
        app._anim_base_limits = None
        app.viz_view = SimpleNamespace(draw=lambda *args: calls.append(args))
        app.viz_canvas = SimpleNamespace(draw_idle=lambda: None)

        dume.DumEApp._draw(app, dume.HOME_ANGLES, 1.0, None, limits)

        self.assertEqual(calls[0][4], dume.span(limits))

    def test_gui_draw_accepts_an_explicit_grid_span_for_pick_mode(self):
        limits = dume.pick_gui.VIEW_3D_LIMITS
        calls = []
        app = dume.DumEApp.__new__(dume.DumEApp)
        app.cfg = dume.CONFIG
        app.viz_view = SimpleNamespace(draw=lambda *args: calls.append(args))
        app.viz_canvas = SimpleNamespace(draw_idle=lambda: None)

        dume.DumEApp._draw(
            app, dume.HOME_ANGLES, 0.5, None, limits,
            grid_span=dume.span(limits),
        )

        self.assertEqual(calls[0][3], limits)
        self.assertEqual(calls[0][4], dume.span(limits))

    def test_gui_fit_view_restores_the_base_box(self):
        limits = dume.origin_centered_limits(
            dume.animation_limits((dume.HOME_ANGLES,), 1.0, None, dume.CONFIG)
        )
        app, draws = self.make_zoom_app(limits)

        app._zoom(dume.ZOOM_IN_FACTOR)
        app._fit_view()

        self.assertEqual(app.view_limits, limits)
        self.assertEqual(app.zoom_factor, 1.0)
        self.assertEqual(draws[-1], limits)

    def test_gui_mouse_wheel_zooms_in_and_out(self):
        limits = dume.origin_centered_limits(
            dume.animation_limits((dume.HOME_ANGLES,), 1.0, None, dume.CONFIG)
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


class FakeVar:
    def __init__(self, value=None):
        self.value = value

    def set(self, value):
        self.value = value

    def get(self):
        return self.value


class FakeWidget:
    def __init__(self):
        self.text = None
        self.packs = 0
        self.forgets = 0
        self.states = []
        self.pack_kwargs = []

    def configure(self, **kwargs):
        if "text" in kwargs:
            self.text = kwargs["text"]
        if "state" in kwargs:
            self.states.append(kwargs["state"])

    def pack(self, **kwargs):
        self.packs += 1
        self.pack_kwargs.append(kwargs)

    def pack_forget(self):
        self.forgets += 1


class FakeRoot:
    def __init__(self):
        self.cancelled = []

    def after_cancel(self, job):
        self.cancelled.append(job)


class KeyboardModeTests(unittest.TestCase):
    def make_app(self, directory, dry_run=False):
        root_state = Path(directory) / "robot_state.json"
        mind_state = Path(directory) / "mind" / "robot_state.json"
        state = dict(dume.DEFAULT_STATE)
        root_state.write_text(json.dumps(state), encoding="utf-8")
        settings = dume.kc.Settings(
            state=root_state, mirror=mind_state, dry_run=dry_run
        )
        held = set()
        controller = dume.kc.KeyboardController(
            settings, dume.kc.HeldKeyReader(held), printer=lambda _: None
        )

        app = dume.DumEApp.__new__(dume.DumEApp)
        app.root = FakeRoot()
        app.cfg = dume.CONFIG
        app.state = dict(state)
        app.viz_mode = FakeVar(value="keyboard")
        app.keyboard_settings = settings
        app.keyboard = controller
        app.keyboard_held = held
        app.keyboard_running = False
        app.keyboard_job = None
        app.keyboard_last_tick = 0.0
        app.keyboard_run_btn = FakeWidget()
        app.keyboard_keys_var = FakeVar(value="-")
        app.keyboard_mode_var = FakeVar(value="STOPPED")
        app.keyboard_dry_var = FakeVar(value=dry_run)
        app.cmd_status = FakeVar(value="Ready")
        for name in ("cmd_frame", "viz_ang", "viz_tgt", "keyboard_frame",
                     "cmd_buttons", "viz_buttons", "keyboard_buttons"):
            setattr(app, name, FakeWidget())
        app.viz_panes = object()

        draws = []
        app._draw = lambda angles, opening=None, target=None: draws.append(
            (angles, opening)
        )
        app._refresh_pose_labels = lambda: None
        app._schedule_keyboard = lambda: None
        return app, draws, root_state

    def test_keyboard_mode_uses_the_shared_controller(self):
        with tempfile.TemporaryDirectory() as directory:
            app, _, _ = self.make_app(directory)

            self.assertIsInstance(app.keyboard, dume.kc.KeyboardController)
            self.assertIs(app.keyboard.pose.__class__, dict)

    def test_keys_are_ignored_in_text_fields_and_other_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            app, _, _ = self.make_app(directory)
            app.keyboard_running = True
            entry = SimpleNamespace(winfo_class=lambda: "TEntry")
            canvas = SimpleNamespace(winfo_class=lambda: "Frame")

            app._on_key_press(SimpleNamespace(widget=entry, keysym="d"))
            self.assertEqual(app.keyboard_held, set())

            app._on_key_press(SimpleNamespace(widget=canvas, keysym="d"))
            self.assertEqual(app.keyboard_held, {"D"})
            app._on_key_release(SimpleNamespace(widget=entry, keysym="d"))
            self.assertEqual(app.keyboard_held, set())

            app._on_key_press(SimpleNamespace(widget=canvas, keysym="d"))
            app._on_key_release(SimpleNamespace(widget=canvas, keysym="d"))
            self.assertEqual(app.keyboard_held, set())

            app.viz_mode.set("command")
            app._on_key_press(SimpleNamespace(widget=canvas, keysym="d"))
            self.assertEqual(app.keyboard_held, set())

    def test_keyboard_tick_writes_and_redraws_the_shared_state(self):
        with tempfile.TemporaryDirectory() as directory:
            app, draws, root_state = self.make_app(directory)
            app.keyboard_running = True
            app.keyboard_held.add("D")

            app._keyboard_tick()

            stored = json.loads(root_state.read_text(encoding="utf-8"))
            self.assertGreater(stored["base"], dume.DEFAULT_STATE["base"])
            self.assertEqual(app.state["base"], stored["base"])
            self.assertEqual(draws[-1][1], stored["gripper"])
            self.assertEqual(tuple(stored), dume.kc.JOINTS)

    def test_dry_run_updates_the_view_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            app, draws, root_state = self.make_app(directory, dry_run=True)
            before = root_state.read_text(encoding="utf-8")
            app.keyboard_running = True
            app.keyboard_held.add("D")

            app._keyboard_tick()

            self.assertEqual(root_state.read_text(encoding="utf-8"), before)
            self.assertGreater(app.state["base"], dume.DEFAULT_STATE["base"])
            self.assertEqual(len(draws), 1)

    def test_stop_key_pauses_the_keyboard_loop(self):
        with tempfile.TemporaryDirectory() as directory:
            app, _, _ = self.make_app(directory)
            app.keyboard_running = True
            app.keyboard_held.add("ESC")

            app._keyboard_tick()

            self.assertFalse(app.keyboard_running)
            self.assertEqual(app.keyboard_held, set())
            self.assertEqual(app.keyboard_run_btn.text, "Start")

    def test_switching_modes_stops_keyboard_and_cancels_its_job(self):
        with tempfile.TemporaryDirectory() as directory:
            app, _, _ = self.make_app(directory)
            app.keyboard_running = True
            app.keyboard_job = "job"
            app.viz_mode.set("angles")

            app._toggle_mode()

            self.assertFalse(app.keyboard_running)
            self.assertEqual(app.root.cancelled, ["job"])

    def test_reset_button_restores_the_default_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            app, draws, _ = self.make_app(directory)
            app.keyboard.pose["base"] = 45.0

            app._keyboard_reset()

            self.assertEqual(
                app.keyboard.pose["base"], dume.DEFAULT_STATE["base"]
            )
            self.assertEqual(len(draws), 1)


class PickPlaceModeTests(unittest.TestCase):
    def make_app(self):
        app = dume.DumEApp.__new__(dume.DumEApp)
        app.root = FakeRoot()
        app.root.destroy = Mock()
        app.cfg = dume.RobotConfig(gripper_fingers=2)
        app.state = dict(dume.DEFAULT_STATE)
        app._angles = dume.HOME_ANGLES
        app._opening = 0.5
        app.viz_mode = FakeVar(value="pick_place")
        app._active_mode = None
        app._anim_job = None
        app.viz_panes = object()
        app.pose_frame = FakeWidget()
        for name in ("cmd_frame", "viz_ang", "viz_tgt", "keyboard_frame",
                     "pick_frame", "cmd_buttons", "viz_buttons",
                     "keyboard_buttons", "pick_buttons", "pick_map_frame",
                     "zoom_in_btn", "zoom_out_btn", "zoom_fit_btn"):
            setattr(app, name, FakeWidget())
        app.pick_controller = SimpleNamespace(
            reset=Mock(), stop=Mock(), run=Mock(),
            after_job="pick-job", running=True,
        )
        app.viz_view = SimpleNamespace(
            draw_pick_place=Mock(), clear=Mock(),
        )
        app.viz_canvas = SimpleNamespace(draw_idle=Mock())
        axis = Mock()
        axis.plot.return_value = [Mock()]
        axis.text.return_value = Mock()
        app.viz_ax = axis

        draws = []
        app._draw = lambda *args, **kwargs: draws.append((args, kwargs))
        app._refresh_pose_labels = lambda: None
        app._stop_keyboard = Mock()
        return app, draws

    def test_entering_pick_mode_uses_the_shared_canvas_and_fixed_map(self):
        app, _ = self.make_app()

        app._toggle_mode()

        self.assertEqual(app.pick_frame.packs, 1)
        self.assertEqual(app.pick_buttons.packs, 1)
        self.assertEqual(
            app.pick_map_frame.pack_kwargs[-1].get("before"), app.pose_frame
        )
        for button in (app.zoom_in_btn, app.zoom_out_btn, app.zoom_fit_btn):
            self.assertEqual(button.states[-1], "disabled")
        app.pick_controller.reset.assert_called_once_with()
        self.assertEqual(
            app.viz_view.draw_pick_place.call_args.kwargs["zones"],
            dume.pick_gui.ZONES,
        )
        self.assertEqual(app.viz_ax.plot.call_count, 2)
        self.assertEqual(app._active_mode, "pick_place")

    def test_leaving_pick_mode_stops_the_sequence_and_clears_the_tray(self):
        app, _ = self.make_app()
        app._toggle_mode()

        app.viz_mode.set("command")
        app._toggle_mode()

        app.pick_controller.stop.assert_called_once()
        self.assertEqual(
            app.viz_view.draw_pick_place.call_args.kwargs["zones"], ()
        )
        self.assertGreater(app.pick_frame.forgets, 0)
        self.assertEqual(app.zoom_in_btn.states[-1], "normal")
        self.assertEqual(app._active_mode, "command")

    def test_reach_change_redraws_home_on_the_fixed_view(self):
        app, draws = self.make_app()
        app.pick_controller.home_angles = dume.pick_gui.HOME_ANGLES

        app._redraw_pick_reach("down", 550.0)

        app.viz_view.clear.assert_called_once_with()
        self.assertEqual(app.viz_ax.plot.call_count, 2)
        self.assertEqual(len(draws), 1)
        self.assertEqual(
            draws[0][1]["grid_span"],
            dume.span(dume.pick_gui.VIEW_3D_LIMITS),
        )

    def test_close_cancels_the_pending_pick_place_timer(self):
        app, _ = self.make_app()
        app._poll_job = "poll-job"
        app._anim_job = "anim-job"
        app.keyboard_job = "key-job"
        app.keyboard = SimpleNamespace(clear_edges=Mock())
        app.keyboard_held = set()
        app.request_token = 0
        app._closed = False
        app.model_requests = queue.Queue()

        app.close()

        self.assertIn("pick-job", app.root.cancelled)
        self.assertIsNone(app.pick_controller.after_job)
        self.assertFalse(app.pick_controller.running)
        app.root.destroy.assert_called_once_with()


class SpawnMapVisibilityTests(unittest.TestCase):
    def test_spawn_map_canvas_widget_is_packed_above_the_pose_panel(self):
        try:
            import matplotlib
            matplotlib.use("TkAgg")
            import tkinter as tk
            root = tk.Tk()
            root.geometry("1120x760")
            root.update()
        except Exception as exc:  # pragma: no cover - depends on local display
            self.skipTest(f"Tk is unavailable: {exc}")

        app = None
        with tempfile.TemporaryDirectory() as directory:
            root_state = Path(directory) / "robot_state.json"
            mind_state = Path(directory) / "mind" / "robot_state.json"
            mind_state.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(dume.DEFAULT_STATE)
            root_state.write_text(payload, encoding="utf-8")
            mind_state.write_text(payload, encoding="utf-8")
            try:
                with patch.object(dume, "ensure_state_file",
                                  return_value=dict(dume.DEFAULT_STATE)), \
                     patch.object(dume, "_write_json",
                                  lambda *args, **kwargs: None), \
                     patch.object(dume, "ROOT_STATE_FILE", root_state), \
                     patch.object(dume, "STATE_FILE", mind_state):
                    app = dume.DumEApp(root)
                    app.viz_mode.set("pick_place")
                    app._toggle_mode()
                    root.update_idletasks()

                    self.assertEqual(app.pick_j3_var.get(), "auto")
                    self.assertEqual(
                        tuple(app.pick_j3_combo["values"]), ("auto", "down")
                    )
                    widget = app.pick_map_canvas.get_tk_widget()
                    self.assertEqual(widget.winfo_manager(), "pack")
                    self.assertGreater(widget.winfo_width(), 1)
                    self.assertGreater(widget.winfo_height(), 1)
                    self.assertLess(
                        app.pick_map_frame.winfo_y(), app.pose_frame.winfo_y()
                    )
            finally:
                if app is not None:
                    app.close()
                elif root.winfo_exists():
                    root.destroy()


class TwoFingerLauncherTests(unittest.TestCase):
    def test_launcher_passes_the_canonical_two_finger_config(self):
        captured = {}
        fake_spec = SimpleNamespace(
            name="dum_e_application",
            loader=SimpleNamespace(exec_module=lambda module: None),
        )

        with patch("importlib.util.spec_from_file_location",
                   return_value=fake_spec), \
             patch("importlib.util.module_from_spec", return_value=dume), \
             patch.object(dume, "main",
                          side_effect=lambda config: captured.update(cfg=config)):
            runpy.run_path(
                str(APP_PATH.parent / "Dum-E-2finger.py"), run_name="__main__"
            )

        self.assertEqual(captured["cfg"].gripper_fingers, 2)
        self.assertEqual(captured["cfg"].finger_count, 2)


if __name__ == "__main__":
    unittest.main()
