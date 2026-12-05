import math
import unittest

from gui.view_limits import (
    box_aspect_for_limits,
    contains_origin,
    grid_ticks,
    origin_centered_limits,
    span,
    zoom_limits,
    zoom_within_bounds,
)


class GridTicksTests(unittest.TestCase):
    def test_ticks_use_the_fixed_300_mm_scale(self):
        self.assertEqual(
            grid_ticks(-700.0, 700.0),
            (-600.0, -300.0, 0.0, 300.0, 600.0),
        )

    def test_zooming_in_keeps_the_same_300_mm_spacing(self):
        base = ((-700.0, 700.0),) * 3
        zoomed = zoom_limits(base, 0.5)
        ticks = grid_ticks(zoomed[0][0], zoomed[0][1])

        self.assertEqual(ticks, (-300.0, 0.0, 300.0))
        self.assertTrue(all(math.isclose(b - a, 300.0)
                            for a, b in zip(ticks, ticks[1:])))

    def test_zoom_out_reveals_more_ticks_at_the_same_300_mm_spacing(self):
        base = ((-700.0, 700.0),) * 3
        zoomed = zoom_limits(base, 2.0)
        ticks = grid_ticks(zoomed[0][0], zoomed[0][1])

        self.assertEqual(
            ticks,
            (-1200.0, -900.0, -600.0, -300.0, 0.0,
             300.0, 600.0, 900.0, 1200.0),
        )
        self.assertTrue(all(math.isclose(b - a, 300.0)
                            for a, b in zip(ticks, ticks[1:])))

    def test_zero_is_kept_while_it_is_visible(self):
        self.assertIn(0.0, grid_ticks(-100.0, 200.0))
        self.assertNotIn(0.0, grid_ticks(100.0, 200.0))

    def test_invalid_step_is_rejected(self):
        with self.assertRaises(ValueError):
            grid_ticks(-1.0, 1.0, 0.0)


class BoxAspectTests(unittest.TestCase):
    def test_box_aspect_follows_the_axis_spans(self):
        limits = ((-1000.0, 1000.0), (-1000.0, 1000.0), (-150.0, 700.0))

        self.assertEqual(box_aspect_for_limits(limits), (2000.0, 2000.0, 850.0))
        self.assertEqual(box_aspect_for_limits(((-1.0, 1.0),) * 3), (2.0, 2.0, 2.0))

    def test_box_aspect_rejects_invalid_limits(self):
        with self.assertRaises(ValueError):
            box_aspect_for_limits(((-1.0, 1.0),) * 2)
        with self.assertRaises(ValueError):
            box_aspect_for_limits(((-1.0, 1.0),) * 2 + ((2.0, 2.0),))


class ZoomLimitsTests(unittest.TestCase):
    LIMITS = ((-1000.0, 500.0), (-200.0, 900.0), (-300.0, 700.0))

    def test_default_zoom_is_anchored_at_the_origin(self):
        zoomed = zoom_limits(self.LIMITS, 0.25)

        self.assertTrue(contains_origin(zoomed))
        self.assertAlmostEqual(zoomed[0][0], -250.0)
        self.assertAlmostEqual(zoomed[0][1], 125.0)

    def test_zoom_out_grows_every_axis(self):
        zoomed = zoom_limits(self.LIMITS, 2.0)

        for (low, high), (new_low, new_high) in zip(self.LIMITS, zoomed):
            self.assertLess(new_low, low)
            self.assertGreater(new_high, high)

    def test_explicit_anchor_preserves_that_centre(self):
        centres = tuple((low + high) / 2.0 for low, high in self.LIMITS)
        zoomed = zoom_limits(self.LIMITS, 0.5, anchor=centres)

        for (low, high), centre, (new_low, new_high) in zip(
            self.LIMITS, centres, zoomed
        ):
            self.assertAlmostEqual((new_low + new_high) / 2.0, centre)
            self.assertAlmostEqual(
                new_high - new_low, (high - low) * 0.5
            )

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            zoom_limits(self.LIMITS, 0)
        with self.assertRaises(ValueError):
            zoom_limits(((-1.0, 1.0),), 2.0)
        with self.assertRaises(ValueError):
            zoom_limits(self.LIMITS, 2.0, anchor=(0.0, 0.0))


class OriginCenteredLimitsTests(unittest.TestCase):
    LIMITS = ((-1000.0, 500.0), (-200.0, 900.0), (-300.0, 700.0))

    def test_centres_every_axis_on_the_arm_origin(self):
        centred = origin_centered_limits(self.LIMITS)

        self.assertEqual(centred, ((-1000.0, 1000.0),) * 3)
        self.assertTrue(all(
            math.isclose((low + high) / 2.0, 0.0) for low, high in centred
        ))

    def test_centred_box_encloses_the_original_box(self):
        centred = origin_centered_limits(self.LIMITS)

        for (low, high), (new_low, new_high) in zip(self.LIMITS, centred):
            self.assertLessEqual(new_low, low)
            self.assertGreaterEqual(new_high, high)

    def test_zoom_preserves_the_origin_centre(self):
        centred = origin_centered_limits(self.LIMITS)

        zoomed = zoom_limits(centred, 0.5)

        self.assertTrue(all(
            math.isclose((low + high) / 2.0, 0.0) for low, high in zoomed
        ))

    def test_rejects_invalid_boxes(self):
        with self.assertRaises(ValueError):
            origin_centered_limits(((-1.0, 1.0),))
        with self.assertRaises(ValueError):
            origin_centered_limits(((0.0, 0.0),) * 3)


class ZoomWithinBoundsTests(unittest.TestCase):
    LIMITS = ((-1000.0, 500.0), (-200.0, 900.0), (-300.0, 700.0))

    def test_within_bounds_returns_an_origin_anchored_box(self):
        result = zoom_within_bounds(self.LIMITS, self.LIMITS, 0.5)

        assert result is not None
        self.assertTrue(contains_origin(result))
        self.assertAlmostEqual(span(result), span(self.LIMITS) * 0.5)

    def test_out_of_bounds_returns_none(self):
        self.assertIsNone(
            zoom_within_bounds(self.LIMITS, self.LIMITS, 0.01)
        )
        self.assertIsNone(
            zoom_within_bounds(self.LIMITS, self.LIMITS, 100.0)
        )

    def test_span_uses_the_first_axis(self):
        self.assertAlmostEqual(span(self.LIMITS), 1500.0)


class ContainsOriginTests(unittest.TestCase):
    def test_origin_inside_and_outside(self):
        self.assertTrue(contains_origin(((-1.0, 1.0),) * 3))
        self.assertFalse(contains_origin(((1.0, 2.0), (-1.0, 1.0), (-1.0, 1.0))))


if __name__ == "__main__":
    unittest.main()

