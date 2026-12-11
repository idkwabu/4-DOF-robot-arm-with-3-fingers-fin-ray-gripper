import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from movements import robot_arm as ra


class CadGripperTests(unittest.TestCase):
    def test_radius_closure_stops_at_cad_mesh_contact(self) -> None:
        for radius in (20.0, 30.0, 40.0):
            with self.subTest(radius=radius):
                closure = ra.closure_for_ball_radius(radius)
                clearance = ra._cad_gripper_clearance(
                    closure, ra._grip_depth(ra.DEFAULT_CONFIG)
                )
                self.assertAlmostEqual(
                    clearance,
                    radius - ra.FINGER_CONTACT_OVERLAP_MM,
                    delta=0.01,
                )

    def test_robot_view_renders_all_cad_finger_facets(self) -> None:
        figure = plt.figure()
        try:
            view = ra.RobotView(
                figure.add_subplot(111, projection="3d")
            )
            view.draw(ra.HOME_ANGLES, opening=0.3)
            figure.canvas.draw()
            expected_facets = sum(
                len(mesh.triangles_mm) for mesh in ra._CAD_FINGER_MESHES
            )
            self.assertEqual(len(view._finger_tube_verts), expected_facets)
            self.assertTrue(view._finger_tubes.get_visible())
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
