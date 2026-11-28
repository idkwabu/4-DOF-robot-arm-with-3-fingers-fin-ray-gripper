import importlib.util
import math
import json
import queue
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch


APP_PATH = Path(__file__).resolve().parents[1] / "Dum-E.py"
sys.path.insert(0, str(APP_PATH.parent / "mind"))
sys.path.insert(0, str(APP_PATH.parent / "movements"))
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
        self.assertEqual(shared["joint1"], (-90.0, 90.0))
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
        target = dume.forward_kinematics(dume.HOME_ANGLES)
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


if __name__ == "__main__":
    unittest.main()
