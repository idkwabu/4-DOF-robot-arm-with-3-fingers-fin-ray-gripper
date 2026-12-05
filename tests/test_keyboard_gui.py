# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false
# pyright: reportOptionalCall=false
# pyright: reportOptionalIterable=false
# pyright: reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KEYBOARD_DIR = REPO_ROOT / "keyboard_control"
MOVEMENTS_DIR = REPO_ROOT / "movements"
for _path in (REPO_ROOT, KEYBOARD_DIR, MOVEMENTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import keyboard_control as kc
import keyboard_gui as kg
import robot_arm as ra


class FakeReader(kc.KeyReader):
    def pressed(self):
        return frozenset()


class FakeVar:
    def __init__(self, value="") -> None:
        self.value = value

    def set(self, value) -> None:
        self.value = value


class FakeView:
    def __init__(self) -> None:
        self.calls = []

    def draw(self, angles, target=None, opening=None, fixed_limits=None) -> None:
        self.calls.append((angles, target, opening, fixed_limits))


class FakeCanvas:
    def __init__(self) -> None:
        self.draws = 0

    def draw_idle(self) -> None:
        self.draws += 1


class NormalizeKeysymTests(unittest.TestCase):
    def test_letters_are_case_insensitive(self):
        for keysym in ("a", "A"):
            self.assertEqual(kg.normalize_keysym(keysym), "A")
        for keysym in ("c", "C"):
            self.assertEqual(kg.normalize_keysym(keysym), "C")
        for keysym in ("p", "P"):
            self.assertEqual(kg.normalize_keysym(keysym), "P")

    def test_arrows_shift_space_control_and_escape(self):
        cases = {
            "Up": "UP",
            "Down": "DOWN",
            "Left": "LEFT",
            "Right": "RIGHT",
            "Shift": "LSHIFT",
            "Shift_L": "LSHIFT",
            "Shift_R": "RSHIFT",
            "space": "SPACE",
            "Control": "CTRL",
            "Control_L": "CTRL",
            "Control_R": "CTRL",
            "Escape": "ESC",
        }
        for keysym, expected in cases.items():
            with self.subTest(keysym=keysym):
                self.assertEqual(kg.normalize_keysym(keysym), expected)

    def test_unused_keys_are_ignored(self):
        self.assertIsNone(kg.normalize_keysym("Return"))
        self.assertIsNone(kg.normalize_keysym("f"))
        self.assertIsNone(kg.normalize_keysym(""))

    def test_scroll_keys_are_blocked_in_the_window(self):
        self.assertEqual(kg.SCROLL_KEYS, frozenset({"UP", "DOWN", "LEFT", "RIGHT", "SPACE"}))


class StateToAnglesTests(unittest.TestCase):
    def test_state_maps_to_renderer_angles(self):
        state = dict(kc.DEFAULT_STATE)
        state.update(
            base=12.5,
            joint1=34.0,
            joint2=56.0,
            joint3=-78.0,
            gripper_roll=90.0,
            gripper=0.25,
        )

        angles = kg.state_to_angles(state)

        self.assertEqual(angles.theta_base, 12.5)
        self.assertEqual(angles.joint1, 34.0)
        self.assertEqual(angles.joint2, 56.0)
        self.assertEqual(angles.joint3, -78.0)
        self.assertEqual(angles.joint4, 90.0)
        self.assertEqual(angles.gripper_roll, 90.0)
        self.assertEqual(state["gripper"], 0.25)


class WorkspaceViewLimitsTests(unittest.TestCase):
    def test_limits_are_a_valid_equal_span_box(self):
        limits = kg.workspace_view_limits()

        self.assertEqual(len(limits), 3)
        spans = []
        for low, high in limits:
            self.assertLess(low, high)
            spans.append(high - low)
            self.assertAlmostEqual((low + high) / 2.0, 0.0, places=6)
        self.assertAlmostEqual(spans[0], spans[1], places=6)
        self.assertAlmostEqual(spans[1], spans[2], places=6)

    def test_view_is_centred_on_the_arm_origin(self):
        limits = kg.workspace_view_limits()

        self.assertTrue(all(
            math.isclose((low + high) / 2.0, 0.0) for low, high in limits
        ))
        self.assertTrue(all(low <= 0.0 <= high for low, high in limits))

    def test_startup_pose_is_enclosed_by_the_fixed_box(self):
        startup = dict(kc.DEFAULT_STATE)
        limits = kg.workspace_view_limits(startup_pose=startup)
        points = ra._plot_points_for_pose(
            kg.state_to_angles(startup), ra.DEFAULT_CONFIG, startup["gripper"], None
        )

        for axis, (low, high) in zip(("x", "y", "z"), limits):
            values = [getattr(point, axis) for point in points]
            self.assertGreaterEqual(min(values), low)
            self.assertLessEqual(max(values), high)

    def test_padding_must_be_positive(self):
        with self.assertRaises(ValueError):
            kg.workspace_view_limits(padding=0)


class ZoomLimitsTests(unittest.TestCase):
    def test_zoom_in_shrinks_and_zoom_out_grows(self):
        limits = kg.workspace_view_limits()
        base_span = limits[0][1] - limits[0][0]

        zoomed_in = kg.zoom_limits(limits, kg.ZOOM_IN_FACTOR)
        zoomed_out = kg.zoom_limits(limits, kg.ZOOM_OUT_FACTOR)

        self.assertLess(zoomed_in[0][1] - zoomed_in[0][0], base_span)
        self.assertGreater(zoomed_out[0][1] - zoomed_out[0][0], base_span)

    def test_zoom_defaults_to_the_origin(self):
        limits = kg.workspace_view_limits()
        zoomed = kg.zoom_limits(limits, 0.05)

        for low, high in zoomed:
            self.assertLessEqual(low, 0.0)
            self.assertGreaterEqual(high, 0.0)

    def test_zoom_keeps_the_workspace_centred_on_the_origin(self):
        limits = kg.workspace_view_limits()
        zoomed = kg.zoom_limits(limits, kg.ZOOM_IN_FACTOR)

        self.assertTrue(all(
            math.isclose((low + high) / 2.0, 0.0) for low, high in zoomed
        ))

    def test_explicit_anchor_can_preserve_the_centre(self):
        limits = kg.workspace_view_limits()
        centres = tuple((low + high) / 2.0 for low, high in limits)
        zoomed = kg.zoom_limits(limits, 0.5, anchor=centres)

        for (low, high), (new_low, new_high) in zip(limits, zoomed):
            self.assertAlmostEqual((low + high) / 2.0, (new_low + new_high) / 2.0)

    def test_invalid_factor_is_rejected(self):
        with self.assertRaises(ValueError):
            kg.zoom_limits(kg.workspace_view_limits(), 0)


class RefreshFixedViewTests(unittest.TestCase):
    def make_simulator(self, limits):
        simulator = kg.KeyboardSimulator.__new__(kg.KeyboardSimulator)
        simulator.pose_vars = {joint: FakeVar() for joint in kc.JOINTS}
        simulator.status_var = FakeVar()
        simulator.active_var = FakeVar()
        simulator.mode_var = FakeVar()
        simulator.settings = SimpleNamespace(dry_run=False)
        simulator.controller = SimpleNamespace(
            pose=dict(kc.DEFAULT_STATE), home_target=None
        )
        simulator.held = set()
        simulator.running = True
        simulator.view = FakeView()
        simulator.canvas = FakeCanvas()
        simulator.view_limits = limits
        simulator.base_limits = limits
        return simulator

    def test_every_refresh_uses_the_same_fixed_limits(self):
        limits = kg.workspace_view_limits()
        simulator = self.make_simulator(limits)

        simulator._refresh()
        simulator.controller.pose = dict(kc.DEFAULT_STATE, base=135)
        simulator._refresh()

        self.assertEqual(len(simulator.view.calls), 2)
        self.assertEqual(simulator.view.calls[0][3], limits)
        self.assertEqual(simulator.view.calls[1][3], limits)
        self.assertEqual(simulator.canvas.draws, 2)
        self.assertAlmostEqual(simulator.view.calls[1][0].theta_base, 135.0)

    def test_zoom_changes_limits_and_redraws_with_them(self):
        limits = kg.workspace_view_limits()
        simulator = self.make_simulator(limits)

        simulator._zoom(kg.ZOOM_IN_FACTOR)

        self.assertNotEqual(simulator.view_limits, limits)
        self.assertEqual(simulator.view.calls[-1][3], simulator.view_limits)
        self.assertEqual(simulator.canvas.draws, 1)

    def test_fit_view_restores_the_full_workspace(self):
        limits = kg.workspace_view_limits()
        simulator = self.make_simulator(limits)
        simulator._zoom(kg.ZOOM_IN_FACTOR)

        simulator._fit_view()

        self.assertEqual(simulator.view_limits, limits)
        self.assertEqual(simulator.view.calls[-1][3], limits)

    def test_mouse_wheel_zooms_in_and_out(self):
        limits = kg.workspace_view_limits()
        simulator = self.make_simulator(limits)

        simulator._on_mouse_wheel(SimpleNamespace(delta=120))
        self.assertLess(
            simulator.view_limits[0][1] - simulator.view_limits[0][0],
            limits[0][1] - limits[0][0],
        )
        self.assertTrue(
            all(low <= 0.0 <= high for low, high in simulator.view_limits)
        )

        simulator._on_mouse_wheel(SimpleNamespace(delta=-120))
        for (low, high), (base_low, base_high) in zip(simulator.view_limits, limits):
            self.assertAlmostEqual(low, base_low)
            self.assertAlmostEqual(high, base_high)


class HeldKeyReaderTests(unittest.TestCase):
    def test_reader_reflects_the_current_set(self):
        held = set()
        reader = kg.HeldKeyReader(held)

        self.assertEqual(reader.pressed(), frozenset())
        held.add("A")
        held.add("SPACE")
        self.assertEqual(reader.pressed(), frozenset({"A", "SPACE"}))
        held.remove("A")
        self.assertEqual(reader.pressed(), frozenset({"SPACE"}))


class ControllerActionTests(unittest.TestCase):
    def make_controller(self, directory, printer=None, **overrides):
        path = Path(directory) / "robot_state.json"
        state = dict(kc.DEFAULT_STATE)
        state.update(overrides)
        path.write_text(json.dumps(state), encoding="utf-8")
        settings = kc.Settings(state=path, mirror=None, dry_run=True)
        controller = kc.KeyboardController(
            settings, FakeReader(), printer=printer or (lambda _: None)
        )
        return controller

    def test_reset_restores_default_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = self.make_controller(directory, base=45)
            controller.tick(0.2, frozenset({"A"}))
            self.assertGreater(controller.pose["base"], 45)

            controller.reset()

            self.assertEqual(controller.pose, kc.DEFAULT_STATE)
            self.assertIsNone(controller.home_target)

    def test_go_home_sets_a_smooth_target(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = self.make_controller(directory, base=0)
            controller.go_home()
            self.assertEqual(controller.home_target, kc.DEFAULT_STATE)

            controller.tick(0.1, frozenset())
            self.assertGreater(controller.pose["base"], 0)
            self.assertLess(controller.pose["base"], kc.DEFAULT_STATE["base"])

    def test_print_pose_uses_the_injected_printer(self):
        messages = []
        with tempfile.TemporaryDirectory() as directory:
            controller = self.make_controller(directory, printer=messages.append)

            controller.print_pose()

        self.assertEqual(len(messages), 1)
        self.assertIn("gripper", messages[0])


if __name__ == "__main__":
    unittest.main()
