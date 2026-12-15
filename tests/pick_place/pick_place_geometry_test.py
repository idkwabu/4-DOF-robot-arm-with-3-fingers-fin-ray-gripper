# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false
# pyright: reportCallIssue=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false
# pyright: reportOptionalCall=false
# pyright: reportOptionalIterable=false
# pyright: reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false
"""Pick-place map, 3D view, collision and renderer tests."""

from __future__ import annotations

import unittest

from tests.pick_place.pick_place_test_support import *  # noqa: F401,F403


class SpawnMapTests(unittest.TestCase):
    def test_map_uses_worst_case_ball_clearance(self) -> None:
        self.assertAlmostEqual(
            app.PICK_INNER_RADIUS_MM,
            ra.BASE_RADIUS_MM + BALL_RADIUS_MAX_MM + COLLISION_MARGIN_MM,
        )
        self.assertAlmostEqual(app.PICK_OUTER_RADIUS_MM, PICK_PLANE.max_radius)
        self.assertGreater(app.PICK_OUTER_RADIUS_MM, 900.0)
        self.assertLess(app.PICK_OUTER_RADIUS_MM, 1100.34)
        self.assertGreater(app.MAP_LIMIT_MM, app.PICK_OUTER_RADIUS_MM)

    def test_reachable_spawn_accepts_any_coordinate_in_the_annulus(self) -> None:
        valid = (
            (412.7, -87.3), (-300.25, 300.5),
            (app.PICK_INNER_RADIUS_MM, 0.0),
            (app.PICK_OUTER_RADIUS_MM, 0.0),
        )
        for x, y in valid:
            self.assertTrue(app.is_reachable_spawn(x, y))
            for z in (BALL_RADIUS_MAX_MM, hover_height()):
                angles = solve_ik(x, y, z)
                self.assertTrue(ra.check_joint_limits(
                    angles.theta_base, angles.joint1, angles.joint2,
                    angles.joint3, CONFIG, angles.joint4,
                ))
        for x, y in (
            (0.0, 0.0), (94.0, 0.0),
            (app.PICK_OUTER_RADIUS_MM + 1.0, 0.0),
            (0.0, app.MAP_LIMIT_MM),
        ):
            self.assertFalse(app.is_reachable_spawn(x, y))

    def test_reachability_map_marks_the_selected_coordinate(self) -> None:
        import matplotlib.pyplot as plt

        figure = plt.figure()
        ax = figure.add_subplot(111)
        selected = (412.7, -87.3)
        marker = app.draw_reachability_map(ax, selected)

        self.assertEqual(len(ax.patches), 4)
        self.assertAlmostEqual(marker.get_xdata()[0], selected[0])
        self.assertAlmostEqual(marker.get_ydata()[0], selected[1])
        self.assertEqual(ax.get_xlim(), (-app.MAP_LIMIT_MM, app.MAP_LIMIT_MM))
        self.assertEqual(ax.get_ylim(), (-app.MAP_LIMIT_MM, app.MAP_LIMIT_MM))
        self.assertIn(-app.PICK_OUTER_RADIUS_MM, ax.get_xticks())
        self.assertIn(app.PICK_OUTER_RADIUS_MM, ax.get_xticks())
        labels = [text.get_text() for text in ax.texts]
        self.assertIn(
            f"{app.PICK_OUTER_RADIUS_MM:.0f} mm reachable limit", labels
        )
        self.assertIn("95 mm clearance", labels)
        self.assertIn(-app.PICK_OUTER_RADIUS_MM, ax.get_xticks())
        self.assertIn(-900.0, ax.get_xticks())
        self.assertIn(900.0, ax.get_xticks())
        plt.close(figure)


class View3DTests(unittest.TestCase):
    def test_3d_limits_expand_well_beyond_the_reach_boundary(self) -> None:
        self.assertGreater(
            app.VIEW_3D_LIMIT_MM, app.PICK_OUTER_RADIUS_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[0][0], -app.VIEW_3D_LIMIT_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[0][1], app.VIEW_3D_LIMIT_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[1][0], -app.VIEW_3D_LIMIT_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[1][1], app.VIEW_3D_LIMIT_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[2][0], app.VIEW_3D_Z_MIN_MM
        )
        self.assertAlmostEqual(
            app.VIEW_3D_LIMITS[2][1], app.VIEW_3D_Z_MAX_MM
        )
        self.assertGreater(app.VIEW_3D_Z_MAX_MM, hover_height())
        ticks = ra.RobotView._grid_ticks(*app.VIEW_3D_LIMITS[0])
        self.assertIn(-600.0, ticks)
        self.assertIn(600.0, ticks)
        self.assertIn(900.0, ticks)

    def test_3d_limits_stay_fixed_between_poses(self) -> None:
        import matplotlib.pyplot as plt

        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        view = ra.RobotView(ax)
        view.draw(HOME, None, HOME_OPENING, app.VIEW_3D_LIMITS)
        far_angles = solve_ik(app.PICK_OUTER_RADIUS_MM, 0.0, hover_height())
        view.draw(far_angles, None, HOME_OPENING, app.VIEW_3D_LIMITS)

        self.assertEqual(ax.get_xlim(), (-app.VIEW_3D_LIMIT_MM,
                                         app.VIEW_3D_LIMIT_MM))
        self.assertEqual(ax.get_ylim(), (-app.VIEW_3D_LIMIT_MM,
                                         app.VIEW_3D_LIMIT_MM))
        self.assertEqual(ax.get_zlim(), (app.VIEW_3D_Z_MIN_MM,
                                         app.VIEW_3D_Z_MAX_MM))
        spans = [high - low for low, high in app.VIEW_3D_LIMITS]
        aspect = ax.get_box_aspect()
        for span, axis_aspect in zip(spans, aspect):
            self.assertAlmostEqual(
                axis_aspect / aspect[0], span / spans[0], places=9
            )
        plt.close(figure)

    def test_3d_reach_boundary_marks_the_outer_radius(self) -> None:
        import matplotlib.pyplot as plt

        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        line, label = app.draw_3d_reach_boundary(ax)
        radii = [
            math.hypot(x, y)
            for x, y in zip(line.get_xdata(), line.get_ydata())
        ]

        expected_label = f"{app.PICK_OUTER_RADIUS_MM:.0f} mm reach boundary"
        self.assertEqual(line.get_label(), expected_label)
        self.assertAlmostEqual(min(radii), app.PICK_OUTER_RADIUS_MM, places=3)
        self.assertAlmostEqual(max(radii), app.PICK_OUTER_RADIUS_MM, places=3)
        self.assertTrue(all(z == 0.0 for z in line.get_data_3d()[2]))
        self.assertEqual(
            label.get_text(), f"{app.PICK_OUTER_RADIUS_MM:.0f} mm reach"
        )
        plt.close(figure)

    def test_simulation_frame_is_wider_than_the_reach_boundary(self) -> None:
        import matplotlib.pyplot as plt

        self.assertGreater(app.SIM_FRAME_MM, app.PICK_OUTER_RADIUS_MM)
        self.assertLess(app.SIM_FRAME_MM, app.VIEW_3D_LIMIT_MM)

        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        line, label = app.draw_3d_simulation_frame(ax)

        self.assertEqual(line.get_label(), "simulation frame")
        self.assertAlmostEqual(max(abs(x) for x in line.get_xdata()),
                               app.SIM_FRAME_MM)
        self.assertAlmostEqual(max(abs(y) for y in line.get_ydata()),
                               app.SIM_FRAME_MM)
        self.assertEqual(
            label.get_text(), f"view +/-{app.VIEW_3D_LIMIT_MM:.0f} mm"
        )
        plt.close(figure)



class PhysicalCollisionTests(unittest.TestCase):
    def test_closure_stops_at_first_contact(self) -> None:
        for radius in (BALL_RADIUS_MIN_MM, BALL_RADIUS_MM, BALL_RADIUS_MAX_MM):
            closure = ra.closure_for_ball_radius(radius)
            contact = radius + ra.FINGER_RADIUS_MM
            self.assertAlmostEqual(ra.finger_clearance(closure), contact, places=3)
            self.assertLess(ra.finger_clearance(1.0), contact)

    def test_oversized_ball_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ra.closure_for_ball_radius(1000.0)

    def test_fingers_never_overlap_ball_across_sequence(self) -> None:
        for radius in (BALL_RADIUS_MIN_MM, BALL_RADIUS_MM, BALL_RADIUS_MAX_MM):
            sequence = build_sequence(
                (300.0, -100.0), (400.0, 100.0),
                ik=solve_ik, home_angles=HOME, ball_radius=radius,
            )
            spawn = ra.CartesianPoint(
                300.0, -100.0, PICK_PLANE.surface_z + radius
            )
            drop = ra.CartesianPoint(
                400.0, 100.0, DROP_ZONE.surface_z + radius
            )
            frames = build_frames(
                sequence, spawn, drop, fk, frames_per_move=12,
                dwell_frames=1, ball_radius=radius,
            )
            for frame in frames:
                distance = ra.min_finger_distance(
                    frame.angles, frame.opening, frame.ball, CONFIG
                )
                self.assertGreaterEqual(
                    distance,
                    frame.ball_radius + ra.FINGER_RADIUS_MM - 1e-3,
                )


    def test_fingers_clear_ball_from_maximum_reach_pick(self) -> None:
        for radius in (BALL_RADIUS_MIN_MM, BALL_RADIUS_MAX_MM):
            for degrees in range(0, 360, 15):
                pick = (
                    PICK_PLANE.max_radius * math.cos(math.radians(degrees)),
                    PICK_PLANE.max_radius * math.sin(math.radians(degrees)),
                )
                drop = (DROP_ZONE.center_x, DROP_ZONE.center_y)
                sequence = build_sequence(
                    pick, drop, ik=solve_ik, home_angles=HOME,
                    ball_radius=radius,
                )
                spawn = ra.CartesianPoint(
                    pick[0], pick[1], PICK_PLANE.surface_z + radius
                )
                drop_point = ra.CartesianPoint(
                    drop[0], drop[1], DROP_ZONE.surface_z + radius
                )
                frames = build_frames(
                    sequence, spawn, drop_point, fk, frames_per_move=8,
                    dwell_frames=1, ball_radius=radius,
                )
                for frame in frames:
                    distance = ra.min_finger_distance(
                        frame.angles, frame.opening, frame.ball, CONFIG
                    )
                    self.assertGreaterEqual(
                        distance,
                        frame.ball_radius + ra.FINGER_RADIUS_MM - 1e-3,
                        f"{degrees} deg, radius {radius:.0f} mm",
                    )


class RobotViewPickPlaceTests(unittest.TestCase):
    def test_robot_view_can_draw_zones_and_ball(self) -> None:
        import matplotlib.pyplot as plt

        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        view = ra.RobotView(ax, zones=(DROP_ZONE,))
        self.assertEqual(len(view._zone_labels), 1)
        self.assertIsInstance(view._ball, Poly3DCollection)
        self.assertFalse(view._ball.get_visible())

        centre = ra.CartesianPoint(400.0, -100.0, 30.0)
        view.draw_pick_place(ball=centre)
        self.assertTrue(view._ball.get_visible())
        points = np.asarray(
            [vertex for quad in view._ball_verts for vertex in quad]
        )
        self.assertEqual(points.shape, (len(view._unit_ball_verts) * 4, 3))
        for axis, value in enumerate((centre.x, centre.y, centre.z)):
            self.assertAlmostEqual(points[:, axis].min(),
                                   value - BALL_RADIUS_MM, places=4)
            self.assertAlmostEqual(points[:, axis].max(),
                                   value + BALL_RADIUS_MM, places=4)

        view.draw_pick_place(ball=None)
        self.assertFalse(view._ball.get_visible())
        view.draw(HOME, None, HOME_OPENING)
        plt.close(figure)

    def test_ball_scales_and_fingers_are_capsules(self) -> None:
        import matplotlib.pyplot as plt

        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
        view = ra.RobotView(ax, zones=(DROP_ZONE,), ball_radius=20.0)

        centre = ra.CartesianPoint(400.0, -100.0, 40.0)
        view.draw_pick_place(ball=centre, ball_radius=40.0)
        points = np.asarray(
            [vertex for quad in view._ball_verts for vertex in quad]
        )
        for axis, value in enumerate((centre.x, centre.y, centre.z)):
            self.assertAlmostEqual(points[:, axis].min(), value - 40.0, places=4)
            self.assertAlmostEqual(points[:, axis].max(), value + 40.0, places=4)

        view.draw(HOME, None, HOME_OPENING)
        self.assertIsInstance(view._finger_tubes, Poly3DCollection)
        self.assertTrue(view._finger_tubes.get_visible())
        self.assertEqual(view._finger_tubes.get_alpha(), 1.0)
        finger_segments = ra.GRIPPER_FINGERS * ra.FINGER_PATH_SAMPLES
        palm_segments = 2 * ra.GRIPPER_FINGERS
        expected_segments = (finger_segments + palm_segments) * (
            ra.FINGER_TUBE_SIDES + 2
        )
        self.assertEqual(len(view._finger_tube_verts), expected_segments)
        self.assertFalse(view._finger_paths.get_visible())
        self.assertFalse(view._palm.get_visible())

        self.assertIsInstance(view._link_tubes, Poly3DCollection)
        self.assertTrue(view._link_tubes.get_visible())
        self.assertEqual(view._link_tubes.get_alpha(), 1.0)
        self.assertEqual(
            len(view._link_tube_verts), 4 * (ra.LINK_TUBE_SIDES + 2)
        )
        plt.close(figure)

    def test_only_the_grid_stays_translucent(self) -> None:
        axis = Mock()
        view = ra.RobotView(axis, zones=(DROP_ZONE,))

        base_call = next(
            call for call in axis.plot_surface.call_args_list
            if call.kwargs.get("label", "").startswith("base platform")
        )
        zone_call = next(
            call for call in axis.plot_surface.call_args_list
            if call.kwargs.get("label") == DROP_ZONE.name
        )
        self.assertEqual(base_call.kwargs["alpha"], 1.0)
        self.assertEqual(zone_call.kwargs["alpha"], 1.0)
        # The grid must render behind every solid part, not through it.
        view._grid.set_zorder.assert_called_once_with(-1)
        # The guide grid keeps its original translucency...
        self.assertTrue(
            any(
                call.kwargs.get("alpha") == 0.35
                for call in axis.plot.call_args_list
            )
        )
        # ...while every other line artist stays opaque.
        self.assertTrue(
            all(
                call.kwargs.get("alpha", 1.0) in (0.35, 1.0)
                for call in axis.plot.call_args_list
            )
        )
