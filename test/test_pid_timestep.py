import unittest

from robopid import RoboPid


class TestPIDTimestep(unittest.TestCase):

    def test_integral_increment_scales_with_timestep(self):
        for dt in (0.25, 2.0):
            with self.subTest(dt=dt):
                pid = RoboPid()
                pid.setGains(0.0, 1.0, 0.0)
                pid.setTimeinc(dt)
                self.assertAlmostEqual(pid.getPid(2.0, 0.0), dt)
                self.assertAlmostEqual(pid.getPid(2.0, 0.0), 2 * dt)

    def test_derivative_increment_scales_with_timestep(self):
        for dt in (0.25, 2.0):
            with self.subTest(dt=dt):
                pid = RoboPid()
                pid.setGains(0.0, 0.0, 1.0)
                pid.setTimeinc(dt)
                self.assertAlmostEqual(pid.getPid(2.0, 0.0), 2.0 / dt)
                self.assertAlmostEqual(pid.getPid(2.0, 0.0), -2.0 / dt)

    def test_constant_error_slope_with_changing_timestep(self):
        pid = RoboPid()
        pid.setGains(0.0, 0.0, 1.0)
        pid.setIntegrateModeOn()
        elapsed = 0.0
        for dt in (0.25, 0.5, 0.125, 1.0):
            elapsed += dt
            pid.setTimeinc(dt)
            # Error increases at a constant rate of 2 units per second.
            self.assertAlmostEqual(pid.getPid(2.0 * elapsed, 0.0), 2.0)

    def test_both_modes_match_discrete_pid_with_variable_steps(self):
        gains = (1.5, 0.7, 0.2)
        iterative = RoboPid()
        integrated = RoboPid()
        integrated.setIntegrateModeOn()
        for pid in (iterative, integrated):
            pid.setGains(*gains)
        previous_error = 0.0
        integral = 0.0
        previous_output = 0.0
        for dt, error in ((0.25, 1.0), (0.5, 2.0), (0.125, -0.5), (1.0, 0.0)):
            integral += dt * (error + previous_error) / 2
            derivative = (error - previous_error) / dt
            expected = gains[0] * error + gains[1] * integral + gains[2] * derivative
            for pid in (iterative, integrated):
                pid.setTimeinc(dt)
            self.assertAlmostEqual(iterative.getPid(error, 0.0), expected - previous_output)
            self.assertAlmostEqual(integrated.getPid(error, 0.0), expected)
            previous_error = error
            previous_output = expected

    def test_default_timestep_preserves_original_increments(self):
        pid = RoboPid()
        pid.setGains(2.0, 3.0, 4.0)
        for error, expected in ((1.0, 7.5), (3.0, 14.0), (2.0, -6.5)):
            self.assertAlmostEqual(pid.getPid(error, 0.0), expected)

    def test_reset_clears_derivative_history_but_preserves_timestep(self):
        pid = RoboPid()
        pid.setGains(0.0, 0.0, 1.0)
        pid.setTimeinc(0.5)
        pid.getPid(1.0, 0.0)
        pid.setTimeinc(0.25)
        pid.reset()
        self.assertEqual(pid.getTimeinc(), 0.25)
        self.assertAlmostEqual(pid.getPid(1.0, 0.0), 4.0)
        pid.resetAll()
        self.assertEqual(pid.getTimeinc(), 1.0)
        pid.setGains(0.0, 0.0, 1.0)
        self.assertAlmostEqual(pid.getPid(1.0, 0.0), 1.0)


if __name__ == "__main__":
    unittest.main()
