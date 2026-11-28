"""Palm-pose IK control for DUM-E using MediaPipe Hands.

A single active hand controls the arm through Cartesian inverse kinematics:

    palm left/right          -> base (atan2(y, x))
    palm forward/back        -> radial reach
    palm up/down             -> grip-point height
    palm tilt (3D normal)    -> joint3 (wrist pitch)
    palm roll about forearm  -> gripper_roll
    thumb-index pinch        -> gripper

Whichever hand MediaPipe detects with the highest confidence is used.  If the
tracked hand changes, the controller automatically re-calibrates so the arm
does not jump.

OpenCV and MediaPipe are imported lazily so the pure mapping helpers can be
imported and tested without a camera or those packages installed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT, REPO_ROOT / "movements"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import robot_arm as arm_kinematics  # noqa: E402
from robot_contract import JOINT_LIMITS, normalize_gripper_value  # noqa: E402

JOINTS: Tuple[str, ...] = (
    "base",
    "joint1",
    "joint2",
    "joint3",
    "gripper_roll",
    "gripper",
)

JOINT_RANGES: Dict[str, Tuple[float, float]] = dict(JOINT_LIMITS)

DEFAULT_STATE: Dict[str, float] = {
    "base": 90.0,
    "joint1": 90.0,
    "joint2": -60.0,
    "joint3": -60.0,
    "gripper_roll": 0.0,
    "gripper": 0.5,
}

ROOT_STATE_FILE = REPO_ROOT / "robot_state.json"
MIND_STATE_FILE = REPO_ROOT / "mind" / "robot_state.json"

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

# MediaPipe Hands landmark indices.
WRIST = 0
THUMB_MCP = 2
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
RING_MCP = 13
PINKY_MCP = 17

X_AXIS = np.array([1.0, 0.0, 0.0])

CONTROL_COLORS: Dict[str, Tuple[int, int, int]] = {
    "BASE": (0, 255, 255),
    "REACH": (0, 200, 255),
    "Z": (0, 255, 0),
    "PITCH": (0, 165, 255),
    "ROLL": (255, 0, 255),
    "GRIP": (255, 255, 0),
}

DEFAULT_RATE_LIMITS: Dict[str, float] = {
    "base": 90.0,
    "joint1": 60.0,
    "joint2": 90.0,
    "joint3": 90.0,
    "gripper_roll": 120.0,
    "gripper": 1.0,
}


def clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into ``[low, high]``."""
    return max(low, min(high, value))


def wrap_deg(angle: float) -> float:
    """Wrap an angle in degrees into ``[-180, 180)``."""
    return (float(angle) + 180.0) % 360.0 - 180.0


def _unit(vector: np.ndarray) -> np.ndarray:
    """Return a unit vector, or the input unchanged when it is degenerate."""
    value = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(value))
    return value / norm if norm > 1e-9 else value


def _as_points(landmarks: Any) -> np.ndarray:
    """Accept MediaPipe landmarks or a plain ``(21, 3)`` array."""
    if isinstance(landmarks, np.ndarray):
        points = landmarks.astype(float)
    else:
        points = np.array(
            [
                [float(getattr(lm, "x", 0.0)),
                 float(getattr(lm, "y", 0.0)),
                 float(getattr(lm, "z", 0.0))]
                for lm in landmarks
            ],
            dtype=float,
        )
    if points.shape != (21, 3):
        raise ValueError(f"Expected 21 hand landmarks, got shape {points.shape}.")
    return points


def palm_center(points: np.ndarray) -> Tuple[float, float]:
    """Normalised image-space centre of the palm."""
    indices = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
    centre = np.mean(points[list(indices), :2], axis=0)
    return float(centre[0]), float(centre[1])


def apparent_hand_size(points: np.ndarray) -> float:
    """Wrist-to-middle-MCP span; smaller means the hand is farther away."""
    return float(np.linalg.norm(points[MIDDLE_MCP][:2] - points[WRIST][:2]))


def palm_normal(points: np.ndarray) -> Tuple[float, float, float]:
    """3D palm normal from the knuckle line crossed with the palm axis."""
    across = points[INDEX_MCP] - points[PINKY_MCP]
    along = points[MIDDLE_MCP] - points[WRIST]
    normal = np.cross(across, along)
    if float(np.linalg.norm(normal)) < 1e-9:
        normal = np.array([0.0, 0.0, -1.0])
    return tuple(float(value) for value in _unit(normal))


def forearm_axis(points: np.ndarray) -> Tuple[float, float, float]:
    """Approximate forearm axis: wrist toward the middle-finger knuckle."""
    axis = points[MIDDLE_MCP] - points[WRIST]
    if float(np.linalg.norm(axis)) < 1e-9:
        axis = np.array([0.0, -1.0, 0.0])
    return tuple(float(value) for value in _unit(axis))


def pinch_ratio(points: np.ndarray) -> float:
    """Thumb-tip/index-tip distance normalised by hand size."""
    gap = float(np.linalg.norm(points[THUMB_TIP][:2] - points[INDEX_TIP][:2]))
    scale = apparent_hand_size(points)
    if scale < 1e-6:
        return 1.0
    return gap / scale


@dataclass(frozen=True)
class HandFeatures:
    """Per-frame measurements taken from one hand."""

    palm_x: float
    palm_y: float
    size: float
    normal: Tuple[float, float, float]
    axis: Tuple[float, float, float]
    pinch: float
    confidence: float = 0.0
    label: str = ""


def extract_features(
    landmarks: Any, confidence: float = 0.0, label: str = ""
) -> HandFeatures:
    """Convert 21 hand landmarks into the values used by the controller."""
    points = _as_points(landmarks)
    palm_x, palm_y = palm_center(points)
    return HandFeatures(
        palm_x=palm_x,
        palm_y=palm_y,
        size=apparent_hand_size(points),
        normal=palm_normal(points),
        axis=forearm_axis(points),
        pinch=pinch_ratio(points),
        confidence=float(confidence),
        label=str(label).lower(),
    )


def _average_vector(values: Iterable[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    total = np.zeros(3, dtype=float)
    items = list(values)
    for item in items:
        total += np.asarray(item, dtype=float)
    return tuple(float(value) for value in _unit(total))


def average_features(samples: Iterable[HandFeatures]) -> HandFeatures:
    """Average calibration samples into one neutral hand reference."""
    items = list(samples)
    if not items:
        raise ValueError("Cannot average an empty calibration sample list.")
    labels = [item.label for item in items if item.label]
    label = labels[0] if labels and all(value == labels[0] for value in labels) else ""
    return HandFeatures(
        palm_x=sum(item.palm_x for item in items) / len(items),
        palm_y=sum(item.palm_y for item in items) / len(items),
        size=sum(item.size for item in items) / len(items),
        normal=_average_vector(item.normal for item in items),
        axis=_average_vector(item.axis for item in items),
        pinch=sum(item.pinch for item in items) / len(items),
        confidence=sum(item.confidence for item in items) / len(items),
        label=label,
    )


def signed_angle(
    current: Tuple[float, float, float],
    neutral: Tuple[float, float, float],
    axis: Tuple[float, float, float] | np.ndarray,
) -> float:
    """Signed angle in degrees from ``neutral`` to ``current`` about ``axis``."""
    axis_vector = _unit(np.asarray(axis, dtype=float))
    current_vector = np.asarray(current, dtype=float)
    neutral_vector = np.asarray(neutral, dtype=float)
    current_vector -= axis_vector * float(np.dot(current_vector, axis_vector))
    neutral_vector -= axis_vector * float(np.dot(neutral_vector, axis_vector))
    if (
        float(np.linalg.norm(current_vector)) < 1e-9
        or float(np.linalg.norm(neutral_vector)) < 1e-9
    ):
        return 0.0
    current_vector = _unit(current_vector)
    neutral_vector = _unit(neutral_vector)
    cosine = clamp(float(np.dot(neutral_vector, current_vector)), -1.0, 1.0)
    sine = float(np.dot(axis_vector, np.cross(neutral_vector, current_vector)))
    return math.degrees(math.atan2(sine, cosine))


def grip_point_from_state(state: Dict[str, float]) -> Tuple[float, float, float]:
    """Forward kinematics for a remembered pose; returns the grip point."""
    opening = normalize_gripper_value(state["gripper"])
    if opening is None:
        raise ValueError(f"gripper={state['gripper']!r} is outside 0..1.")
    point = arm_kinematics.forward_kinematics(
        state["base"],
        state["joint1"],
        state["joint2"],
        state["joint3"],
        arm_kinematics.DEFAULT_CONFIG,
        opening,
        state["gripper_roll"],
    )
    return point.coords()


@dataclass
class Calibration:
    """Neutral hand pose plus the arm pose and grip point at control start."""

    neutral: Optional[HandFeatures] = None
    baseline: Dict[str, float] = field(default_factory=lambda: DEFAULT_STATE.copy())
    grip_origin: Optional[Tuple[float, float, float]] = None

    def __post_init__(self) -> None:
        if self.grip_origin is None:
            self.grip_origin = grip_point_from_state(self.baseline)


@dataclass(frozen=True)
class MappingConfig:
    """Tunable gains for palm-pose to Cartesian-target conversion."""

    base_span_deg: float = 180.0
    height_span_mm: float = 500.0
    reach_min_mm: float = 200.0
    reach_max_mm: float = 950.0
    pitch_gain: float = 1.0
    roll_gain: float = 1.0
    pinch_closed_ratio: float = 0.08


def map_features_to_pose(
    feature: Optional[HandFeatures],
    calibration: Calibration,
    config: MappingConfig,
    current: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Map the active hand pose to a complete six-joint pose via IK.

    A missing hand leaves every joint at ``current`` (or the captured baseline),
    so losing the hand never snaps the arm.  If the IK target is unreachable or
    violates a joint limit, the previous pose is held.
    """
    state = dict(current) if current is not None else dict(calibration.baseline)
    if feature is None or calibration.neutral is None:
        return state
    neutral = calibration.neutral

    base = clamp(
        calibration.baseline["base"]
        + (feature.palm_x - neutral.palm_x) * config.base_span_deg,
        -180.0,
        180.0,
    )
    pitch_low, pitch_high = JOINT_RANGES["joint3"]
    roll_low, roll_high = JOINT_RANGES["gripper_roll"]
    pitch = clamp(
        calibration.baseline["joint3"]
        + signed_angle(feature.normal, neutral.normal, X_AXIS) * config.pitch_gain,
        pitch_low,
        pitch_high,
    )
    roll = clamp(
        calibration.baseline["gripper_roll"]
        + signed_angle(feature.normal, neutral.normal, feature.axis) * config.roll_gain,
        roll_low,
        roll_high,
    )

    origin = calibration.grip_origin or grip_point_from_state(calibration.baseline)
    origin_reach = max(math.hypot(origin[0], origin[1]), 1.0)
    neutral_size = max(neutral.size, 1e-4)
    current_size = max(feature.size, 1e-4)
    reach = clamp(
        origin_reach * neutral_size / current_size,
        config.reach_min_mm,
        config.reach_max_mm,
    )
    height = clamp(
        origin[2] + (neutral.palm_y - feature.palm_y) * config.height_span_mm,
        0.0,
        1000.0,
    )
    x = reach * math.cos(math.radians(base))
    y = reach * math.sin(math.radians(base))

    angles = None
    for joint2_up in (True, False):
        try:
            candidate = arm_kinematics.inverse_kinematics(
                x, y, height,
                joint2_up=joint2_up,
                joint3=pitch,
                gripper_roll=roll,
            )
        except ValueError:
            continue
        if arm_kinematics.check_joint_limits(
            candidate.theta_base, candidate.joint1, candidate.joint2,
            candidate.joint3, arm_kinematics.DEFAULT_CONFIG, roll,
        ):
            angles = candidate
            break
    if angles is None:
        return state

    open_ratio = neutral.pinch
    closed_ratio = config.pinch_closed_ratio
    baseline_grip = clamp(
        calibration.baseline["gripper"], *JOINT_RANGES["gripper"]
    )
    if feature.pinch <= closed_ratio:
        gripper = 0.0
    elif open_ratio <= closed_ratio + 1e-6:
        gripper = baseline_grip
    elif feature.pinch <= open_ratio:
        fraction = clamp(
            (feature.pinch - closed_ratio) / (open_ratio - closed_ratio), 0.0, 1.0
        )
        gripper = baseline_grip * fraction
    else:
        extra = clamp(
            (feature.pinch - open_ratio) / (open_ratio - closed_ratio), 0.0, 1.0
        )
        gripper = baseline_grip + extra * (1.0 - baseline_grip)
    gripper = clamp(gripper, *JOINT_RANGES["gripper"])

    state.update(
        {
            "base": float(angles.theta_base),
            "joint1": float(angles.joint1),
            "joint2": float(angles.joint2),
            "joint3": float(angles.joint3),
            "gripper_roll": float(roll),
            "gripper": gripper,
        }
    )
    return state


class Smoother:
    """Deadband, EMA smoothing, and per-joint rate limiting."""

    def __init__(
        self,
        state: Dict[str, float],
        ema: float,
        deadband: float,
        interval: float,
        rate_limits: Optional[Dict[str, float]] = None,
    ) -> None:
        if not 0.0 < ema <= 1.0:
            raise ValueError("ema must be in (0, 1].")
        if interval <= 0:
            raise ValueError("interval must be greater than zero.")
        self.value = {joint: float(state[joint]) for joint in JOINTS}
        self.ema = ema
        self.deadband = deadband
        self.interval = interval
        self.rate_limits = dict(DEFAULT_RATE_LIMITS if rate_limits is None else rate_limits)

    def update(self, target: Dict[str, float]) -> Dict[str, float]:
        """Advance one smoothing tick toward ``target``."""
        for joint in JOINTS:
            current = self.value[joint]
            desired = float(target[joint])
            delta = wrap_deg(desired - current) if joint in ("base", "gripper_roll") else desired - current
            # Joint angles are in degrees; the gripper is a 0..1 fraction, so
            # the degree-sized deadband would freeze it completely.
            deadband = (
                min(self.deadband, 0.01) if joint == "gripper" else self.deadband
            )
            if abs(delta) < deadband:
                continue
            eased = current + self.ema * delta
            step = clamp(
                eased - current,
                -self.rate_limits[joint] * self.interval,
                self.rate_limits[joint] * self.interval,
            )
            low, high = JOINT_RANGES[joint]
            self.value[joint] = clamp(current + step, low, high)
        return dict(self.value)


def load_state(path: Path = ROOT_STATE_FILE) -> Dict[str, float]:
    """Load valid joints from the root state, falling back to the mind copy."""
    state = DEFAULT_STATE.copy()
    candidates = [path] if path != ROOT_STATE_FILE else [ROOT_STATE_FILE, MIND_STATE_FILE]
    for candidate in candidates:
        try:
            stored = json.loads(candidate.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            continue
        if not isinstance(stored, dict):
            continue
        for joint in JOINTS:
            value = stored.get(joint)
            if joint == "gripper":
                value = normalize_gripper_value(value)
            low, high = JOINT_RANGES[joint]
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and low <= value <= high
            ):
                state[joint] = float(value)
    return state


def _json_number(value: float) -> float:
    """Round noise away while keeping the state file human-readable."""
    return round(float(value), 6)


def _replace_state_file(temp: Path, path: Path, attempts: int = 8) -> None:
    """Replace ``path`` with ``temp``, tolerating brief Windows file locks."""
    last_error: Optional[OSError] = None
    for _ in range(attempts):
        try:
            os.replace(temp, path)
            return
        except PermissionError as error:
            last_error = error
            time.sleep(0.025)
    data = temp.read_bytes()
    for _ in range(attempts):
        try:
            with path.open("wb") as handle:
                handle.write(data)
            temp.unlink(missing_ok=True)
            return
        except PermissionError as error:
            last_error = error
            time.sleep(0.025)
    raise RuntimeError(
        f"Could not update {path}: the file is locked or inaccessible ({last_error})."
    ) from last_error


def write_state_files(state: Dict[str, float], primary: Path, mirror: Optional[Path]) -> None:
    """Atomically write the pose to the primary and optional mirror files."""
    payload = {joint: _json_number(state[joint]) for joint in JOINTS}
    for path in (primary, mirror):
        if path is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(
            f"{path.name}.tmp.{os.getpid()}.{time.perf_counter_ns()}"
        )
        try:
            with temp.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
            _replace_state_file(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def pose_changed(a: Dict[str, float], b: Dict[str, float], tolerance: float = 1e-4) -> bool:
    """True when any joint differs by more than ``tolerance``."""
    return any(abs(a[joint] - b[joint]) > tolerance for joint in JOINTS)


def ensure_hand_model(path: Path = HAND_MODEL_PATH, url: str = HAND_MODEL_URL) -> Path:
    """Download the MediaPipe hand model once, then reuse the cached file."""
    if path.is_file() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe hand model to {path} ...", flush=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        urllib.request.urlretrieve(url, temp)
        if temp.stat().st_size == 0:
            raise RuntimeError("downloaded hand model is empty")
        temp.replace(path)
    except Exception as error:
        temp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the hand model from {url}: {error}"
        ) from error
    return path


class HandTracker:
    """Webcam/MediaPipe loop that turns palm pose into robot poses."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cv2: Any = None
        self.mp: Any = None
        self.vision: Any = None
        self.cap: Any = None
        self.hands: Any = None
        self.drawing: Any = None

        baseline = load_state(args.state)
        self.calibration = Calibration(baseline=baseline)
        self.smoother = Smoother(baseline, args.ema, args.deadband, args.poll)
        self.mapping = MappingConfig(
            base_span_deg=args.base_span,
            height_span_mm=args.height_span,
            reach_min_mm=args.reach_min,
            reach_max_mm=args.reach_max,
            pitch_gain=args.pitch_gain,
            roll_gain=args.roll_gain,
            pinch_closed_ratio=args.pinch_closed_ratio,
        )

        self.active = False
        self.active_label = ""
        self.previous_feature: Optional[HandFeatures] = None
        self.last_seen = 0.0
        self.last_written: Dict[str, float] = dict(self.smoother.value)
        self._last_timestamp_ms = 0
        self._label_positions: list[Tuple[str, Tuple[int, int, int], int, int]] = []

    # -- setup ---------------------------------------------------------
    def open(self) -> None:
        """Open the camera and build a MediaPipe Tasks hand landmarker."""
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as error:
            raise RuntimeError(
                "OpenCV and MediaPipe are required: pip install opencv-python mediapipe"
            ) from error
        self.cv2 = cv2
        self.mp = mp
        self.vision = mp_vision

        model_path = ensure_hand_model(Path(self.args.model), HAND_MODEL_URL)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=self.args.min_detection_confidence,
            min_hand_presence_confidence=self.args.min_detection_confidence,
            min_tracking_confidence=self.args.min_tracking_confidence,
        )
        self.hands = mp_vision.HandLandmarker.create_from_options(options)
        self.drawing = mp_vision.drawing_utils

        self.cap = cv2.VideoCapture(self.args.camera)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.args.camera}.")

    def close(self) -> None:
        """Release the camera and MediaPipe resources."""
        if self.hands is not None:
            self.hands.close()
            self.hands = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.cv2 is not None:
            self.cv2.destroyAllWindows()

    # -- frame handling -------------------------------------------------
    def read_hands(self) -> Tuple[Any, Optional[HandFeatures]]:
        """Read one frame and return the display plus the most confident hand."""
        ok, frame = self.cap.read()
        if not ok:
            return None, None
        self._label_positions = []
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = time.perf_counter_ns() // 1_000_000
        timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        results = self.hands.detect_for_video(image, timestamp_ms)

        best_landmarks = None
        best_feature: Optional[HandFeatures] = None
        for landmarks, handedness in zip(results.hand_landmarks, results.handedness):
            category = handedness[0] if handedness else None
            confidence = float(getattr(category, "score", 0.0))
            label = (
                getattr(category, "category_name", "")
                or getattr(category, "display_name", "")
                or ""
            )
            feature = extract_features(landmarks, confidence, label)
            if best_feature is None or confidence > best_feature.confidence:
                best_feature = feature
                best_landmarks = landmarks

        if best_landmarks is not None and not self.args.no_landmarks:
            self.drawing.draw_landmarks(
                frame,
                best_landmarks,
                self.vision.HandLandmarksConnections.HAND_CONNECTIONS,
            )
            self._draw_control_segments(frame, best_landmarks)

        mirrored = not self.args.no_mirror
        display = self.cv2.flip(frame, 1) if mirrored else frame
        self._draw_labels(display, mirrored)
        return display, best_feature

    def _draw_status(self, image: Any, lines: Iterable[str]) -> None:
        if image is None:
            return
        for index, line in enumerate(lines):
            self.cv2.putText(
                image, line, (12, 24 + index * 20),
                self.cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1,
                self.cv2.LINE_AA,
            )

    def _draw_control_segments(self, frame: Any, landmarks: Any) -> None:
        """Highlight the palm measurements that drive the robot."""
        height, width = frame.shape[:2]

        def point(index: int) -> Tuple[int, int]:
            return int(landmarks[index].x * width), int(landmarks[index].y * height)

        wrist = point(WRIST)
        middle = point(MIDDLE_MCP)
        index = point(INDEX_MCP)
        pinky = point(PINKY_MCP)
        thumb = point(THUMB_TIP)
        index_tip = point(INDEX_TIP)
        centre = (
            (wrist[0] + middle[0] + index[0] + pinky[0]) // 4,
            (wrist[1] + middle[1] + index[1] + pinky[1]) // 4,
        )

        for start, end, label in (
            (wrist, middle, "REACH"),
            (index, pinky, "ROLL"),
            (thumb, index_tip, "GRIP"),
        ):
            color = CONTROL_COLORS[label]
            self.cv2.line(frame, start, end, color, 3)
            self._label_positions.append((label, color, end[0] + 6, end[1] - 6))
        self.cv2.circle(frame, centre, 5, CONTROL_COLORS["BASE"], -1)
        self._label_positions.append(("BASE", CONTROL_COLORS["BASE"], centre[0] + 8, centre[1] + 4))
        self._label_positions.append(("Z", CONTROL_COLORS["Z"], centre[0] + 8, centre[1] - 14))
        self._label_positions.append(
            ("PITCH", CONTROL_COLORS["PITCH"], index[0] + 6, index[1] - 10)
        )

    def _draw_labels(self, image: Any, mirrored: bool) -> None:
        """Draw labels after mirroring so the text stays readable."""
        if image is None:
            return
        height, width = image.shape[:2]
        for text, color, x, y in self._label_positions:
            draw_x = width - 1 - x if mirrored else x
            draw_x = int(clamp(draw_x, 0, width - 1))
            draw_y = int(clamp(y, 12, height - 4))
            self.cv2.putText(
                image, text, (draw_x, draw_y), self.cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 3, self.cv2.LINE_AA,
            )
            self.cv2.putText(
                image, text, (draw_x, draw_y), self.cv2.FONT_HERSHEY_SIMPLEX,
                0.6, color, 1, self.cv2.LINE_AA,
            )

    # -- calibration ----------------------------------------------------
    def calibrate(self) -> None:
        """Capture a neutral palm pose from whichever hand is visible."""
        samples: list[HandFeatures] = []
        deadline = time.perf_counter() + self.args.calibration_seconds
        window = "DUM-E hand control"
        while time.perf_counter() < deadline:
            display, feature = self.read_hands()
            if display is None:
                continue
            if feature is not None:
                samples.append(feature)
            remaining = max(0.0, deadline - time.perf_counter())
            self._draw_status(
                display,
                [
                    f"Calibrating neutral palm: {remaining:.1f}s",
                    "Hold one hand relaxed in front of the camera.",
                    "Press q to quit.",
                ],
            )
            self.cv2.imshow(window, display)
            if self.cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

        if len(samples) < 3:
            raise RuntimeError(
                "No hand was visible long enough to calibrate; check lighting and framing."
            )
        self.calibration.neutral = average_features(samples)
        self.calibration.grip_origin = grip_point_from_state(self.calibration.baseline)
        self.active = True
        self.active_label = self.calibration.neutral.label
        self.previous_feature = self.calibration.neutral
        self.last_seen = time.perf_counter()

    # -- live loop ------------------------------------------------------
    def _looks_like_new_hand(
        self, previous: HandFeatures, feature: HandFeatures
    ) -> bool:
        """Detect a hand swap when MediaPipe did not provide usable labels."""
        jump = math.hypot(
            feature.palm_x - previous.palm_x, feature.palm_y - previous.palm_y
        )
        size_ratio = max(feature.size, 1e-4) / max(previous.size, 1e-4)
        return jump > 0.35 or size_ratio < 0.6 or size_ratio > 1.7

    def _rebaseline(self, feature: HandFeatures) -> None:
        """Treat the newly selected hand as neutral at the current arm pose."""
        self.calibration.baseline = dict(self.smoother.value)
        self.calibration.neutral = feature
        self.calibration.grip_origin = grip_point_from_state(self.calibration.baseline)
        self.active_label = feature.label

    def _update_active(self, feature: Optional[HandFeatures], now: float) -> None:
        if feature is None:
            if self.active and now - self.last_seen > self.args.hand_loss_grace:
                self.active = False
                self.previous_feature = None
            return
        label_changed = bool(
            self.active_label and feature.label and feature.label != self.active_label
        )
        unlabeled_swap = bool(
            self.active
            and not self.active_label
            and not feature.label
            and self.previous_feature is not None
            and self._looks_like_new_hand(self.previous_feature, feature)
        )
        if not self.active or label_changed or unlabeled_swap:
            self._rebaseline(feature)
        self.active = True
        self.previous_feature = feature
        self.last_seen = now

    def run(self) -> None:
        """Run the live control loop until ``q`` is pressed or the camera stops."""
        window = "DUM-E hand control"
        print("Control active. Press q in the camera window to stop.")
        last_tick = 0.0
        while True:
            display, feature = self.read_hands()
            if display is None:
                print("Camera stopped.", file=sys.stderr)
                break
            now = time.perf_counter()
            self._update_active(feature, now)
            pose = self.smoother.update(
                map_features_to_pose(
                    feature if self.active else None,
                    self.calibration,
                    self.mapping,
                    self.smoother.value,
                )
            )

            if now - last_tick >= self.args.poll:
                last_tick = now
                if self.args.dry_run:
                    summary = " ".join(f"{joint}={pose[joint]:7.2f}" for joint in JOINTS)
                    print(f"\r{summary}", end="", flush=True)
                elif pose_changed(pose, self.last_written):
                    mirror = MIND_STATE_FILE if self.args.state == ROOT_STATE_FILE else None
                    write_state_files(pose, self.args.state, mirror)
                    self.last_written = dict(pose)

            self._draw_status(
                display,
                [
                    "q = quit",
                    f"hand: {'tracking ' + self.active_label if self.active else 'hold'}",
                    f"base={pose['base']:.1f} j1={pose['joint1']:.1f} "
                    f"j2={pose['joint2']:.1f} j3={pose['joint3']:.1f}",
                    f"roll={pose['gripper_roll']:.1f} grip={pose['gripper']:.3f}",
                ],
            )
            self.cv2.imshow(window, display)
            if self.cv2.waitKey(1) & 0xFF == ord("q"):
                break
        print()


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface."""
    parser = argparse.ArgumentParser(
        description="Control DUM-E with palm-pose inverse kinematics via MediaPipe."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--model", type=Path, default=HAND_MODEL_PATH,
        help=f"MediaPipe hand model path (default: {HAND_MODEL_PATH})",
    )
    parser.add_argument(
        "--state", type=Path, default=ROOT_STATE_FILE,
        help=f"Primary state file (default: {ROOT_STATE_FILE})",
    )
    parser.add_argument(
        "--poll", type=float, default=0.05,
        help="Pose write interval in seconds (default: 0.05 = 20 Hz)",
    )
    parser.add_argument("--ema", type=float, default=0.25, help="Smoothing alpha (default: 0.25)")
    parser.add_argument("--deadband", type=float, default=2.0, help="Ignore changes below this size")
    parser.add_argument(
        "--hand-loss-grace", type=float, default=0.3,
        help="Seconds a hand may vanish before entering hold mode",
    )
    parser.add_argument(
        "--calibration-seconds", type=float, default=3.0,
        help="Neutral-pose calibration duration (default: 3)",
    )
    parser.add_argument(
        "--base-span", type=float, default=180.0,
        help="Degrees of base rotation across the full frame width (default: 180)",
    )
    parser.add_argument(
        "--height-span", type=float, default=500.0,
        help="Millimetres of height across the full frame height (default: 500)",
    )
    parser.add_argument("--reach-min", type=float, default=200.0, help="Minimum IK reach in mm")
    parser.add_argument("--reach-max", type=float, default=950.0, help="Maximum IK reach in mm")
    parser.add_argument("--pitch-gain", type=float, default=1.0)
    parser.add_argument("--roll-gain", type=float, default=1.0)
    parser.add_argument("--pinch-closed-ratio", type=float, default=0.08)
    parser.add_argument("--min-detection-confidence", type=float, default=0.6)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.6)
    parser.add_argument("--swap-hands", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--show-landmarks", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--no-mirror", action="store_true", help="Do not flip the camera preview horizontally."
    )
    parser.add_argument(
        "--no-landmarks", action="store_true",
        help="Disable landmark, control-segment, and label overlays.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print angles instead of writing robot_state.json.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    if args.poll <= 0:
        print("--poll must be greater than zero.", file=sys.stderr)
        return 2
    if args.reach_min <= 0 or args.reach_max <= args.reach_min:
        print("Require 0 < --reach-min < --reach-max.", file=sys.stderr)
        return 2
    tracker = HandTracker(args)
    try:
        tracker.open()
        tracker.calibrate()
        tracker.run()
    except KeyboardInterrupt:
        print("\nStopped.")
    except RuntimeError as error:
        print(f"Hand control error: {error}", file=sys.stderr)
        return 1
    finally:
        tracker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
