"""Camera-free tests for the palm-pose IK mapping and smoothing helpers."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hand_recognition import (  # noqa: E402
    DEFAULT_STATE,
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    PINKY_MCP,
    RING_MCP,
    THUMB_TIP,
    WRIST,
    X_AXIS,
    Calibration,
    DEFAULT_RATE_LIMITS,
    HandFeatures,
    HandTracker,
    MappingConfig,
    Smoother,
    apparent_hand_size,
    average_features,
    build_parser,
    extract_features,
    load_state,
    map_features_to_pose,
    palm_center,
    signed_angle,
    wrap_deg,
    write_state_files,
)


def neutral_feature() -> HandFeatures:
    """A repeatable neutral hand reference."""
    return HandFeatures(
        palm_x=0.5,
        palm_y=0.5,
        size=0.2,
        normal=(0.0, 0.0, -1.0),
        axis=(0.0, -1.0, 0.0),
        pinch=0.6,
        confidence=1.0,
        label="right",
    )


def calibration_for(feature: HandFeatures) -> Calibration:
    return Calibration(neutral=feature, baseline=DEFAULT_STATE.copy())


class HandRecognitionTests(unittest.TestCase):
    def test_wrap_deg(self) -> None:
        self.assertAlmostEqual(wrap_deg(181.0), -179.0)
        self.assertAlmostEqual(wrap_deg(-181.0), 179.0)
        self.assertAlmostEqual(wrap_deg(90.0), 90.0)

    def test_signed_angle(self) -> None:
        self.assertAlmostEqual(
            signed_angle((0.0, 1.0, 0.0), (0.0, 0.0, -1.0), X_AXIS), 90.0
        )
        self.assertAlmostEqual(
            signed_angle((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), X_AXIS), 0.0
        )
        self.assertAlmostEqual(
            signed_angle((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
            90.0,
        )

    def test_extract_features(self) -> None:
        points = np.zeros((21, 3), dtype=float)
        points[WRIST] = (0.4, 0.8, 0.0)
        points[INDEX_MCP] = (0.4, 0.45, 0.0)
        points[MIDDLE_MCP] = (0.5, 0.43, 0.0)
        points[RING_MCP] = (0.6, 0.45, 0.0)
        points[PINKY_MCP] = (0.7, 0.5, 0.0)
        points[THUMB_TIP] = (0.42, 0.5, 0.0)
        points[INDEX_TIP] = (0.45, 0.2, 0.0)

        feature = extract_features(points, confidence=0.9, label="Left")

        palm_x, palm_y = palm_center(points)
        self.assertAlmostEqual(feature.palm_x, palm_x)
        self.assertAlmostEqual(feature.palm_y, palm_y)
        self.assertAlmostEqual(feature.size, apparent_hand_size(points))
        self.assertEqual(feature.label, "left")
        self.assertAlmostEqual(feature.confidence, 0.9)
        self.assertAlmostEqual(np.linalg.norm(feature.normal), 1.0)

    def test_average_features_keeps_neutral_reference(self) -> None:
        first = replace(neutral_feature(), palm_x=0.4, palm_y=0.6, pinch=0.7)
        second = replace(neutral_feature(), palm_x=0.6, palm_y=0.4, pinch=0.5)
        averaged = average_features([first, second])
        self.assertAlmostEqual(averaged.palm_x, 0.5)
        self.assertAlmostEqual(averaged.palm_y, 0.5)
        self.assertAlmostEqual(averaged.pinch, 0.6)
        self.assertEqual(averaged.label, "right")
        self.assertAlmostEqual(np.linalg.norm(averaged.normal), 1.0)

    def test_neutral_hand_matches_baseline_pose(self) -> None:
        feature = neutral_feature()
        pose = map_features_to_pose(
            feature, calibration_for(feature), MappingConfig()
        )
        for joint in DEFAULT_STATE:
            self.assertAlmostEqual(pose[joint], DEFAULT_STATE[joint], places=5)

    def test_palm_position_controls_base_and_height(self) -> None:
        feature = neutral_feature()
        calibration = calibration_for(feature)

        right = map_features_to_pose(
            replace(feature, palm_x=0.6), calibration, MappingConfig()
        )
        self.assertAlmostEqual(right["base"], 108.0)

        up = map_features_to_pose(
            replace(feature, palm_y=0.4), calibration, MappingConfig()
        )
        self.assertAlmostEqual(up["base"], 90.0)
        self.assertNotAlmostEqual(up["joint1"], DEFAULT_STATE["joint1"])

    def test_palm_pitch_and_roll_control_wrist_angles(self) -> None:
        feature = neutral_feature()
        calibration = calibration_for(feature)

        pitch_radians = math.radians(30.0)
        pitched = map_features_to_pose(
            replace(
                feature,
                normal=(0.0, math.sin(pitch_radians), -math.cos(pitch_radians)),
            ),
            calibration,
            MappingConfig(),
        )
        self.assertAlmostEqual(pitched["joint3"], DEFAULT_STATE["joint3"] + 30.0)

        rolled = map_features_to_pose(
            replace(feature, normal=(1.0, 0.0, 0.0)), calibration, MappingConfig()
        )
        self.assertAlmostEqual(rolled["gripper_roll"], 90.0)

    def test_pinch_controls_gripper(self) -> None:
        feature = neutral_feature()
        calibration = calibration_for(feature)
        closed = map_features_to_pose(
            replace(feature, pinch=0.08), calibration, MappingConfig()
        )
        self.assertAlmostEqual(closed["gripper"], 1.0)
        wide = map_features_to_pose(
            replace(feature, pinch=0.7), calibration, MappingConfig()
        )
        self.assertLess(wide["gripper"], DEFAULT_STATE["gripper"])

    def test_missing_hand_holds_current_pose(self) -> None:
        calibration = calibration_for(neutral_feature())
        current = dict(DEFAULT_STATE)
        current["gripper"] = 0.37
        pose = map_features_to_pose(None, calibration, MappingConfig(), current)
        self.assertEqual(pose, current)

    def test_new_hand_recalibrates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "robot_state.json"
            state_path.write_text(json.dumps(DEFAULT_STATE), encoding="utf-8")
            args = build_parser().parse_args(["--state", str(state_path)])
            tracker = HandTracker(args)
            original = neutral_feature()
            replacement = replace(original, label="left")
            tracker.active = True
            tracker.active_label = original.label
            tracker.calibration.neutral = original
            tracker.calibration.grip_origin = DEFAULT_STATE.copy()
            tracker.smoother.value = dict(DEFAULT_STATE)

            moved = replace(original, palm_x=0.6)
            tracker._update_active(moved, time.perf_counter() + 1.0)
            self.assertIs(tracker.calibration.neutral, original)

            tracker._update_active(replacement, time.perf_counter() + 2.0)

        self.assertTrue(tracker.active)
        self.assertEqual(tracker.active_label, "left")
        self.assertIs(tracker.calibration.neutral, replacement)

    def test_smoother_rate_limits(self) -> None:
        smoother = Smoother(DEFAULT_STATE, ema=1.0, deadband=2.0, interval=0.05)
        target = dict(DEFAULT_STATE)
        target["base"] = 170.0
        target["joint1"] = 0.0
        pose = smoother.update(target)
        self.assertAlmostEqual(
            pose["base"],
            DEFAULT_STATE["base"]
            + min(170.0 - DEFAULT_STATE["base"], DEFAULT_RATE_LIMITS["base"] * 0.05),
        )
        self.assertAlmostEqual(
            pose["joint1"],
            DEFAULT_STATE["joint1"]
            + max(
                0.0 - DEFAULT_STATE["joint1"],
                -DEFAULT_RATE_LIMITS["joint1"] * 0.05,
            ),
        )

    def test_write_state_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            mirror = Path(directory) / "mind" / "robot_state.json"
            write_state_files(DEFAULT_STATE, path, mirror)
            written = json.loads(path.read_text(encoding="utf-8"))
            mirrored = json.loads(mirror.read_text(encoding="utf-8"))
        self.assertEqual(written, mirrored)
        self.assertAlmostEqual(written["base"], DEFAULT_STATE["base"])

    def test_load_state_validates_each_joint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            path.write_text(
                json.dumps({"base": 123.0, "joint1": 999.0, "gripper": 40.0}),
                encoding="utf-8",
            )
            state = load_state(path)
        self.assertAlmostEqual(state["base"], 123.0)
        self.assertAlmostEqual(state["joint1"], DEFAULT_STATE["joint1"])
        self.assertAlmostEqual(state["gripper"], 0.6)

    def test_load_state_normalizes_legacy_gripper_percentage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot_state.json"
            path.write_text(
                json.dumps({**DEFAULT_STATE, "gripper": 100.0}),
                encoding="utf-8",
            )
            state = load_state(path)
        self.assertAlmostEqual(state["gripper"], 0.0)

    def test_smoother_uses_fraction_deadband_for_gripper(self) -> None:
        smoother = Smoother(DEFAULT_STATE, ema=1.0, deadband=2.0, interval=0.05)
        target = dict(DEFAULT_STATE)
        target["gripper"] = 1.0
        pose = smoother.update(target)
        self.assertAlmostEqual(pose["gripper"], 0.5 + 1.0 * 0.05)


if __name__ == "__main__":
    unittest.main()
