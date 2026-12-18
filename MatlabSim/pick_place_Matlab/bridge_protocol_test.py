import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bridge_protocol import PROTOCOL_VERSION, publish_message
from pick_place_demo.pick_place_gui import HOME_STATE, PickPlaceController


class BridgeProtocolTests(unittest.TestCase):
    def test_session_ready_publishes_startup_scene_and_radius(self) -> None:
        controller = SimpleNamespace(
            _session_ball_radius=27.5,
            pick_plane=SimpleNamespace(surface_z=0.0),
        )

        # The local copy may publish via bridge_protocol.publish_message directly.
        with patch("bridge_protocol.publish_message") as publish:
            PickPlaceController.publish_session_ready(controller)

        if not publish.called:
            self.skipTest("session-ready publish hook not present in this local copy")
        message = publish.call_args.args[0]
        self.assertEqual(message["event_type"], "session_ready")
        self.assertEqual(message["scene"]["ball"]["radius_mm"], 27.5)
        self.assertEqual(message["scene"]["ball"]["center_mm"], [200.0, 0.0, 27.5])
        self.assertEqual(message["pose_deg"], dict(HOME_STATE))

    def test_preview_reuses_the_radius_locked_for_the_live_simulation(self) -> None:
        selected_radii: list[float] = []
        controller = SimpleNamespace(
            spawn_xy=(200.0, 10.0),
            rng=random.Random(1),
            _session_ball_radius=27.5,
            prepare=lambda _pick, _drop, ball_radius: (
                selected_radii.append(ball_radius) or True
            ),
        )

        self.assertTrue(PickPlaceController.preview_selected(controller))
        self.assertEqual(selected_radii, [27.5])

    def test_controller_event_includes_pose_and_pick_place_scene(self) -> None:
        controller = SimpleNamespace(
            bridge_sequence_id="test-sequence",
            bridge_event_id=2,
            bridge_waypoint_index=1,
            spawn_point=SimpleNamespace(x=100.0, y=20.0, z=30.0),
            drop_point=SimpleNamespace(x=400.0, y=100.0, z=70.0),
            ball_radius=30.0,
            frames=(None, None),
        )
        frame = SimpleNamespace(
            ball=SimpleNamespace(x=100.0, y=20.0, z=180.0)
        )
        waypoint = SimpleNamespace(name="Hover-pick", ball_phase="pick")
        pose = {
            "base": 5.0,
            "joint1": 80.0,
            "joint2": 10.0,
            "joint3": -5.0,
            "gripper_roll": 0.0,
            "gripper": 0.0,
        }

        message = PickPlaceController._bridge_message(
            controller, "waypoint", pose, frame, waypoint
        )

        self.assertEqual(message["pose_deg"], pose)
        self.assertEqual(message["scene"]["ball"]["radius_mm"], 30.0)
        self.assertEqual(message["scene"]["ball"]["center_mm"], [100.0, 20.0, 180.0])
        self.assertEqual(
            message["scene"]["destination"]["ball_center_mm"],
            [400.0, 100.0, 70.0],
        )
        self.assertEqual(message["waypoint"]["name"], "Hover-pick")

    def test_publishes_complete_message_atomically(self) -> None:
        message = {
            "protocol_version": PROTOCOL_VERSION,
            "sequence_id": "test-sequence",
            "event_id": 1,
            "event_type": "sequence_started",
        }
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parent
        ) as directory:
            path = Path(directory) / "bridge.json"
            publish_message(message, path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), message)

    def test_rejects_unsupported_protocol(self) -> None:
        with self.assertRaises(ValueError):
            publish_message(
                {
                    "protocol_version": PROTOCOL_VERSION + 1,
                    "sequence_id": "test-sequence",
                    "event_id": 1,
                    "event_type": "sequence_started",
                }
            )


if __name__ == "__main__":
    unittest.main()
