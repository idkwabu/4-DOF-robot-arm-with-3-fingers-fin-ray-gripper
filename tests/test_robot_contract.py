import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.robot_contract import normalize_gripper_value, replace_with_retry


class NormalizeGripperValueTests(unittest.TestCase):
    def test_normalized_closure_values_are_unchanged(self) -> None:
        self.assertEqual(normalize_gripper_value(0.0), 0.0)
        self.assertEqual(normalize_gripper_value(1.0), 1.0)
        self.assertEqual(normalize_gripper_value(0.25), 0.25)

    def test_legacy_percentage_is_inverted(self) -> None:
        self.assertEqual(normalize_gripper_value(100), 0.0)
        self.assertEqual(normalize_gripper_value(25), 0.75)

    def test_unusable_values_are_rejected(self) -> None:
        self.assertIsNone(normalize_gripper_value(150))
        self.assertIsNone(normalize_gripper_value(-1))
        self.assertIsNone(normalize_gripper_value("0.5"))


class ReplaceWithRetryTests(unittest.TestCase):
    def test_retries_a_transient_windows_lock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "robot_state.json"
            target.write_text("old", encoding="utf-8")
            temp = target.with_name(target.name + ".tmp")
            temp.write_text("new", encoding="utf-8")

            real_replace = os.replace
            calls = []

            def flaky_replace(source, destination):
                calls.append((source, destination))
                if len(calls) == 1:
                    raise PermissionError(5, "Access is denied")
                return real_replace(source, destination)

            with patch("core.robot_contract.os.replace", side_effect=flaky_replace):
                replace_with_retry(temp, target, attempts=3, delay=0)

            self.assertEqual(len(calls), 2)
            self.assertEqual(target.read_text(encoding="utf-8"), "new")
            self.assertFalse(temp.exists())

    def test_falls_back_to_in_place_write_when_replace_stays_locked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "robot_state.json"
            target.write_text("old", encoding="utf-8")
            temp = target.with_name(target.name + ".tmp")
            temp.write_text("new", encoding="utf-8")

            with patch("core.robot_contract.os.replace",
                       side_effect=PermissionError(5, "Access is denied")):
                replace_with_retry(temp, target, attempts=2, delay=0)

            self.assertEqual(target.read_text(encoding="utf-8"), "new")
            self.assertFalse(temp.exists())


if __name__ == "__main__":
    unittest.main()


