import json
import tempfile
import unittest
from pathlib import Path

import motor_controller


class MotorControllerTests(unittest.TestCase):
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
                motor_controller.load_motor_commands(path),
                (0, 0, 0, 120, -180, 180),
            )

    def test_joint1_maps_directly_to_the_actuator_range(self):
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

            self.assertEqual(motor_controller.load_motor_commands(path)[1], 180)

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
                motor_controller.load_motor_commands(path)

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
                motor_controller.load_motor_commands(path),
                (0, 0, 0, 0, 0, 90),
            )

    def test_legacy_gripper_percentage_is_normalized(self):
        # 100 is a legacy *opening* percentage: fully open -> 0 MG996R degrees.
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
                motor_controller.load_motor_commands(path),
                (0, 0, 0, 0, 0, 0),
            )

    def test_gripper_endpoints_map_to_open_and_closed_degrees(self):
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
                    motor_controller.load_motor_commands(path)[-1], expected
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
                motor_controller.load_motor_commands(path)

    def test_channel_map_matches_the_chosen_hardware(self):
        self.assertEqual(
            [(c.key, c.actuator, c.bus, c.address) for c in motor_controller.MOTOR_CHANNELS],
            [
                ("base", "AK45-36 V3", "can", 1),
                ("joint1", "AK60-39 V3", "can", 2),
                ("joint2", "AK45-36 V3", "can", 3),
                ("joint3", "AK45-10 V3", "can", 4),
                ("gripper_roll", "AK-10 V3", "can", 5),
                ("gripper", "MG996R", "pwm", 13),
            ],
        )

    def test_wire_format_uses_signed_degrees(self):
        self.assertEqual(
            motor_controller.format_commands((90.0, 120.0, -105.0, -75.0, 0.0, 90.0)),
            "90,120,-105,-75,0,90",
        )

    def test_echo_is_compared_numerically(self):
        motor_controller.verify_echo((90.0, -105.0), (90.0, -105.0))
        with self.assertRaisesRegex(RuntimeError, "joint1"):
            motor_controller.verify_echo((90.0, -105.0), (90.0, -100.0))


if __name__ == "__main__":
    unittest.main()
