import json
import tempfile
import unittest
from pathlib import Path

import servo_controller


class ServoControllerTests(unittest.TestCase):
    def test_roll_is_validated_and_sent_before_gripper_closure(self):
        state = {
            "base": 0,
            "joint1": 0,
            "joint2": 0,
            "joint3": 120,
            "gripper_roll": -180,
            "gripper": 1.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            path.write_text(json.dumps(state), encoding="utf-8")

            self.assertEqual(
                servo_controller.load_servo_positions(path),
                (90, 0, 90, 180, 0, 180),
            )

    def test_joint1_maps_directly_to_the_servo_range(self):
        state = {
            "base": 0,
            "joint1": 180,
            "joint2": 0,
            "joint3": 0,
            "gripper_roll": 0,
            "gripper": 0.5,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            path.write_text(json.dumps(state), encoding="utf-8")

            self.assertEqual(servo_controller.load_servo_positions(path)[1], 180)

    def test_out_of_range_roll_is_rejected(self):
        state = {
            "base": 0,
            "joint1": 0,
            "joint2": 0,
            "joint3": 0,
            "gripper_roll": 180.1,
            "gripper": 0.5,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            path.write_text(json.dumps(state), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "gripper_roll"):
                servo_controller.load_servo_positions(path)

    def test_legacy_state_defaults_missing_roll_to_zero(self):
        state = {
            "base": 0,
            "joint1": 0,
            "joint2": 0,
            "joint3": 0,
            "gripper": 0.5,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            path.write_text(json.dumps(state), encoding="utf-8")

            self.assertEqual(
                servo_controller.load_servo_positions(path),
                (90, 0, 90, 90, 90, 90),
            )

    def test_legacy_gripper_percentage_is_normalized(self):
        state = {
            "base": 0,
            "joint1": 0,
            "joint2": 0,
            "joint3": 0,
            "gripper_roll": 0,
            "gripper": 100,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            path.write_text(json.dumps(state), encoding="utf-8")

            self.assertEqual(
                servo_controller.load_servo_positions(path),
                (90, 0, 90, 90, 90, 0),
            )

    def test_gripper_endpoints_map_to_open_and_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            for value, expected in ((0.0, 0), (1.0, 180)):
                state = {
                    "base": 0,
                    "joint1": 0,
                    "joint2": 0,
                    "joint3": 0,
                    "gripper_roll": 0,
                    "gripper": value,
                }
                path.write_text(json.dumps(state), encoding="utf-8")
                self.assertEqual(
                    servo_controller.load_servo_positions(path)[-1], expected
                )

    def test_out_of_range_gripper_is_rejected(self):
        state = {
            "base": 0,
            "joint1": 0,
            "joint2": 0,
            "joint3": 0,
            "gripper_roll": 0,
            "gripper": 150,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            path.write_text(json.dumps(state), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "gripper"):
                servo_controller.load_servo_positions(path)


if __name__ == "__main__":
    unittest.main()
