import unittest

import numpy as np
from point_and_pick.wrist_pd import WristPD, framed, prepare_start


class WristPDTests(unittest.TestCase):
    def controller(self, kd: float = 0.15) -> WristPD:
        return WristPD(
            np.array([0.0, 0.2, -0.3, 0.0, -0.5]),
            np.full(5, -2.0),
            np.full(5, 2.0),
            kd=kd,
        )

    def test_feedback_converges_without_moving_other_joints(self) -> None:
        controller = self.controller()
        current = controller.start.copy()
        desired = current + np.array([0.3, 0.0, 0.0, -0.2, 0.0])
        previous = current.copy()
        for step in range(240):
            goal = controller.step(desired, current, 1.0 + step * 0.05)
            np.testing.assert_allclose(goal[[1, 2, 4]], [0.2, -0.3, -0.5])
            self.assertLessEqual(float(np.max(np.abs(goal - previous))), 0.012501)
            self.assertLessEqual(float(np.max(np.abs(goal - current))), 0.060001)
            previous = goal.copy()
            current += 0.5 * (goal - current)
        np.testing.assert_allclose(current, desired, atol=0.002)

    def test_derivative_damps_an_approaching_target(self) -> None:
        pd, proportional = self.controller(), self.controller(kd=0.0)
        current = pd.start.copy()
        desired = current.copy()
        desired[0] = 0.04
        for controller in (pd, proportional):
            controller.step(desired, current, 1.0)
        desired[0] = 0.02
        damped = pd.step(desired, current, 1.05)
        undamped = proportional.step(desired, current, 1.05)
        self.assertLess(damped[0], undamped[0])

    def test_motion_stays_inside_excursion_and_joint_limits(self) -> None:
        controller = self.controller()
        controller.upper[0] = 0.12
        current = controller.start.copy()
        desired = current + np.array([1.5, 0, 0, -1.5, 0])
        for step in range(200):
            current = controller.step(desired, current, 1.0 + step * 0.05)
        self.assertAlmostEqual(current[0], 0.1)
        self.assertAlmostEqual(current[3], -np.pi / 6)

    def test_bad_timestamps_and_nonfinite_inputs_are_refused(self) -> None:
        for timestamp in (1.0, 0.9, 1.5):
            with self.subTest(timestamp=timestamp):
                controller = self.controller()
                controller.step(controller.start, controller.start, 1.0)
                with self.assertRaises(ValueError):
                    controller.step(controller.start, controller.start, timestamp)
        controller = self.controller()
        with self.assertRaises(ValueError):
            controller.step(np.full(5, np.nan), controller.start, 1.0)

    def test_settling_requires_the_whole_object_in_view(self) -> None:
        size, aim = (1280, 720), (640.0, 288.0)
        self.assertTrue(framed((570, 240, 710, 336), size, aim))
        self.assertFalse(framed((570, 240, 710, 720), size, aim))
        self.assertFalse(framed((100, 240, 240, 336), size, aim))

    def test_watch_preparation_only_returns_aim_joints_inside_range(self) -> None:
        start = np.array([0.2, 0.6, -1.2, np.radians(100.1), -1.5])
        lower, upper = np.full(5, -2.0), np.full(5, 2.0)
        upper[3] = np.radians(95)
        safe = prepare_start(start, lower, upper)
        self.assertAlmostEqual(float(np.degrees(safe[3])), 91.0)
        np.testing.assert_array_equal(safe[[0, 1, 2, 4]], start[[0, 1, 2, 4]])
        start[3] = np.radians(110)
        with self.assertRaises(ValueError):
            prepare_start(start, lower, upper)


if __name__ == "__main__":
    unittest.main()
