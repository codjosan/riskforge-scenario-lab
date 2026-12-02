import math
from statistics import stdev
import unittest

from riskforge.market import FACTORS, REDUCED, generate_history
from riskforge.scenarios import (
    METHODS, ScenarioConfig, build_tape, cholesky_psd, ewma_residuals,
    generate, mean_covariance,
)


class ScenarioTests(unittest.TestCase):
    def test_all_generators_are_reproducible_and_finite(self):
        history = generate_history(7, 80)
        for method in METHODS:
            with self.subTest(method=method):
                config = ScenarioConfig(method, count=20)
                rows = generate(history, config)
                self.assertEqual(rows, generate(history, config))
                self.assertEqual(len(rows), 20)
                self.assertTrue(all(len(row) == 12 for row in rows))
                self.assertTrue(all(math.isfinite(x) for row in rows for x in row))

    def test_historical_retains_calendar_order_and_joint_moves(self):
        history = ((1, 10), (2, 20), (3, 30), (4, 40))
        self.assertEqual(generate(history, ScenarioConfig("historical", count=2, days=2)),
                         ((5, 50), (7, 70)))

    def test_one_block_preserves_contiguity(self):
        history = tuple((i, 2 * i) for i in range(10))
        result = generate(history, ScenarioConfig("block", count=100, days=3, block_length=3))
        valid = {(3 * i + 3, 6 * i + 6) for i in range(8)}
        self.assertTrue(set(result) <= valid)
        self.assertGreater(len(set(result)), 1)

    def test_covariance_shrinkage(self):
        means, covariance = mean_covariance(((1, 2), (2, 4), (3, 6)), 0.5)
        self.assertEqual(means, (2, 4))
        self.assertEqual(covariance, [[1, 1], [1, 4]])
        lower = cholesky_psd(covariance)
        self.assertAlmostEqual(lower[1][0] ** 2 + lower[1][1] ** 2, 4)

    def test_singular_covariance_and_constant_factor(self):
        history = ((1, 2, 7), (2, 4, 7), (3, 6, 7))
        for method in ("gaussian", "student-t"):
            config = ScenarioConfig(method, count=20, days=2, shrinkage=0)
            for x, y, constant in generate(history, config):
                self.assertAlmostEqual(y, 2*x)
                self.assertEqual(constant, 14)

    def test_gaussian_horizon_scales_variance(self):
        history = ((-1.0,), (0.0,), (1.0,))
        rows = generate(history, ScenarioConfig("gaussian", count=4000, days=4))
        self.assertAlmostEqual(stdev(row[0] for row in rows), 2.0, delta=0.1)

    def test_student_t_has_heavier_empirical_tail(self):
        history = ((-1.0,), (0.0,), (1.0,))
        gaussian = generate(history, ScenarioConfig("gaussian", count=6000, days=1))
        student = generate(history, ScenarioConfig("student-t", count=6000, days=1,
                                                  degrees_of_freedom=4))
        self.assertGreater(sum(abs(row[0]) > 3.5 for row in student),
                           sum(abs(row[0]) > 3.5 for row in gaussian))

    def test_filter_has_no_future_dependency_for_earlier_residual(self):
        rows = ((1.0,), (2.0,), (9.0,))
        residuals, _ = ewma_residuals(rows, 0.5)
        self.assertEqual(residuals[0], (2.0,))
        self.assertEqual(residuals, ewma_residuals(rows + ((100.0,),), 0.5)[0][:-1])

    def test_independent_fit_and_streams(self):
        history = generate_history(7, 80)
        horizons = tuple(factor.horizon for factor in FACTORS)
        config = ScenarioConfig("gaussian", count=20)
        tape = build_tape(horizons, REDUCED, history, history, config)
        stressed = generate_history(8, 80, stressed=True)
        changed = build_tape(horizons, REDUCED, history, stressed, config)
        self.assertNotEqual(tape.current, tape.stressed)
        self.assertEqual(tape.current, changed.current)
        self.assertNotEqual(tape.stressed, changed.stressed)

    def test_invalid_input(self):
        for history in (((1,), (2, 3)), ((1,), (float("nan"),))):
            with self.assertRaises(ValueError):
                generate(history, ScenarioConfig("gaussian"))
        with self.assertRaises(ValueError):
            generate(((1,), (2,)), ScenarioConfig("student-t", degrees_of_freedom=2))
