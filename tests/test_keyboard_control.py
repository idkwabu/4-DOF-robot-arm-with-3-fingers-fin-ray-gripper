import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
KEYBOARD_DIR = REPO_ROOT / "keyboard_control"
for _path in (REPO_ROOT, KEYBOARD_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import keyboard_control as kb


def write_state(path: Path, **overrides) -> None:
    state = dict(kb.DEFAULT_STATE)
    state.update(overrides)
    path.write_text(json.dumps(state), encoding="utf-8")


class FakeReader(kb.KeyReader):
    def __init__(self) -> None:
        self.keys = frozenset()

    def pressed(self):
        return self.keys


class KeyboardControlTests(unittest.TestCase):
    def controller(self, directory, **overrides):
        path = Path(directory) / "robot_state.json"
        write_state(path, **overrides)
        settings = kb.Settings(state=path, mirror=None, dry_run=True)
        messages = []
        controller = kb.KeyboardController(settings, FakeReader(), printer=messages.append)
        return controller, messages

    def test_load_state_normalizes_legacy_gripper_and_keeps_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            path.write_text(
                json.dumps({"base": 45, "gripper": 100}), encoding="utf-8"
            )

            state = kb.load_state(path)

        self.assertEqual(state["base"], 45.0)
        self.assertEqual(state["gripper"], 0.0)
        self.assertEqual(state["joint1"], kb.DEFAULT_STATE["joint1"])

    def test_load_state_falls_back_to_mind_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "robot_state.json"
            mind = Path(directory) / "mind" / "robot_state.json"
            mind.parent.mkdir()
            write_state(mind, base=135)

            with patch.object(kb, "ROOT_STATE_FILE", root), patch.object(
                kb, "MIND_STATE_FILE", mind
            ):
                state = kb.load_state(root)

        self.assertEqual(state["base"], 135.0)

    def test_load_state_rejects_bad_values_per_joint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            path.write_text(
                json.dumps({"base": "bad", "joint1": 999, "gripper": -1}),
                encoding="utf-8",
            )

            state = kb.load_state(path)

        self.assertEqual(state["base"], kb.DEFAULT_STATE["base"])
        self.assertEqual(state["joint1"], kb.DEFAULT_STATE["joint1"])
        self.assertEqual(state["gripper"], kb.DEFAULT_STATE["gripper"])

    def test_every_jog_key_maps_to_the_expected_joint(self):
        cases = (
            ("A", "base", 1.0),
            ("D", "base", -1.0),
            ("W", "joint1", -1.0),
            ("S", "joint1", 1.0),
            ("Q", "joint2", 1.0),
            ("E", "joint2", -1.0),
            ("UP", "joint3", 1.0),
            ("DOWN", "joint3", -1.0),
            ("LEFT", "gripper_roll", -1.0),
            ("RIGHT", "gripper_roll", 1.0),
        )
        with tempfile.TemporaryDirectory() as directory:
            for key, joint, direction in cases:
                controller, _ = self.controller(
                    directory, base=0, joint1=90, joint2=0, joint3=0,
                    gripper_roll=0,
                )
                controller.tick(0.2, frozenset({key}))
                speed = controller._speed(joint)
                self.assertAlmostEqual(
                    controller.pose[joint],
                    controller.startup_pose[joint] + direction * speed * 0.2,
                )

    def test_shift_opens_and_v_closes_the_gripper(self):
        with tempfile.TemporaryDirectory() as directory:
            opened, _ = self.controller(directory, gripper=0.5)
            opened.tick(0.25, frozenset({"LSHIFT"}))
            self.assertAlmostEqual(opened.pose["gripper"], 0.3)

            closed, _ = self.controller(directory, gripper=0.5)
            closed.tick(0.25, frozenset({"V"}))
            self.assertAlmostEqual(closed.pose["gripper"], 0.7)

            right_shift, _ = self.controller(directory, gripper=0.5)
            right_shift.tick(0.25, frozenset({"RSHIFT"}))
            self.assertAlmostEqual(right_shift.pose["gripper"], 0.3)

            space, _ = self.controller(directory, gripper=0.5)
            space.tick(0.25, frozenset({"SPACE"}))
            self.assertAlmostEqual(space.pose["gripper"], 0.5)

    def test_joint1_clamps_at_both_ends_of_its_range(self):
        with tempfile.TemporaryDirectory() as directory:
            low, _ = self.controller(directory, joint1=0)
            low.tick(0.2, frozenset({"W"}))
            self.assertEqual(low.pose["joint1"], 0.0)

            high, _ = self.controller(directory, joint1=180)
            high.tick(0.2, frozenset({"S"}))
            self.assertEqual(high.pose["joint1"], 180.0)

    def test_opposing_keys_cancel_and_values_stay_in_range(self):
        with tempfile.TemporaryDirectory() as directory:
            controller, _ = self.controller(
                directory, base=180, joint2=150, gripper=1.0
            )
            controller.tick(0.5, frozenset({"A", "D", "Q", "LSHIFT", "V"}))
            self.assertEqual(controller.pose["base"], 180.0)
            self.assertEqual(controller.pose["joint2"], 150.0)
            self.assertEqual(controller.pose["gripper"], 1.0)

    def test_reset_key_returns_to_the_default_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            controller, _ = self.controller(directory, base=45)
            controller.tick(0.2, frozenset({"A"}))
            self.assertGreater(controller.pose["base"], 45)

            controller.tick(0.2, frozenset({"R"}))
            self.assertEqual(controller.pose, kb.DEFAULT_STATE)

            controller.tick(0.2, frozenset({"R"}))
            self.assertEqual(controller.pose, kb.DEFAULT_STATE)

    def test_home_key_eases_to_the_default_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            controller, _ = self.controller(directory, base=0)
            controller.tick(0.1, frozenset({"H"}))
            for _ in range(20):
                controller.tick(0.1, frozenset())

            self.assertEqual(controller.pose, kb.DEFAULT_STATE)
            self.assertIsNone(controller.home_target)

    def test_print_key_fires_once_per_press(self):
        with tempfile.TemporaryDirectory() as directory:
            controller, messages = self.controller(directory)
            controller.tick(0.1, frozenset({"P"}))
            controller.tick(0.1, frozenset({"P"}))
            self.assertEqual(len(messages), 1)

            controller.tick(0.1, frozenset())
            controller.tick(0.1, frozenset({"P"}))
            self.assertEqual(len(messages), 2)
            self.assertIn("gripper", messages[0])

    def test_stop_keys_end_the_loop(self):
        with tempfile.TemporaryDirectory() as directory:
            controller, _ = self.controller(directory)
            self.assertFalse(controller.tick(0.1, frozenset({"ESC"})))

            controller, _ = self.controller(directory)
            self.assertFalse(controller.tick(0.1, frozenset({"CTRL", "C"})))

    def test_manual_input_cancels_an_active_home_move(self):
        with tempfile.TemporaryDirectory() as directory:
            controller, _ = self.controller(directory, base=0)
            controller.tick(0.1, frozenset({"H"}))
            controller.tick(0.1, frozenset({"A"}))
            self.assertIsNone(controller.home_target)

    def test_write_state_files_writes_primary_and_mirror(self):
        with tempfile.TemporaryDirectory() as directory:
            primary = Path(directory) / "robot_state.json"
            mirror = Path(directory) / "mind" / "robot_state.json"
            state = dict(kb.DEFAULT_STATE)
            state["gripper"] = 0.123456789

            kb.write_state_files(state, primary, mirror)

            for path in (primary, mirror):
                stored = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(tuple(stored), kb.JOINTS)
                self.assertEqual(stored["gripper"], 0.123457)

    def test_write_state_files_skips_a_missing_mirror(self):
        with tempfile.TemporaryDirectory() as directory:
            primary = Path(directory) / "robot_state.json"

            kb.write_state_files(dict(kb.DEFAULT_STATE), primary, None)

            self.assertTrue(primary.exists())
            self.assertFalse((Path(directory) / "mind").exists())

    def test_parser_defaults(self):
        args = kb.build_parser().parse_args([])
        self.assertEqual(args.poll, 0.05)
        self.assertEqual(args.speed, 45.0)
        self.assertEqual(args.roll_speed, 90.0)
        self.assertEqual(args.grip_speed, 0.8)
        self.assertFalse(args.dry_run)
        self.assertFalse(args.no_mirror)


class SharedTkHelpersTests(unittest.TestCase):
    def test_normalize_keysym_maps_aliases_and_plain_letters(self):
        self.assertEqual(kb.normalize_keysym("d"), "D")
        self.assertEqual(kb.normalize_keysym("Shift_L"), "LSHIFT")
        self.assertEqual(kb.normalize_keysym("v"), "V")
        self.assertEqual(kb.normalize_keysym("space"), "SPACE")
        self.assertEqual(kb.normalize_keysym("Escape"), "ESC")
        self.assertIsNone(kb.normalize_keysym("Return"))

    def test_held_key_reader_reflects_a_mutable_set(self):
        held = set()
        reader = kb.HeldKeyReader(held)

        self.assertEqual(reader.pressed(), frozenset())
        held.add("A")
        self.assertEqual(reader.pressed(), frozenset({"A"}))

    def test_clear_edges_forgets_previous_pressed_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            write_state(path)
            settings = kb.Settings(state=path, mirror=None)
            controller = kb.KeyboardController(
                settings, kb.HeldKeyReader(set()), printer=lambda _: None
            )

            controller._previous_pressed = frozenset({"P"})
            controller.clear_edges()

            self.assertEqual(controller._previous_pressed, frozenset())


if __name__ == "__main__":
    unittest.main()
