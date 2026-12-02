import math
import unittest

from riskforge import Engine, Tape, Trade, batch_report, expected_shortfall


class RiskTests(unittest.TestCase):
    def test_fractional_tail_and_signed_es(self):
        self.assertAlmostEqual(expected_shortfall([8, 5, 1, 0], 0.625), 7)
        self.assertAlmostEqual(expected_shortfall([-4, -2], 0.5), -2)

    def test_liquidity_mask_cross_gamma_and_stress(self):
        tape = Tape((10, 20), frozenset({1}), ((-1, -1), (1, 1)),
                    ((-2, -2), (2, 2)))
        trade = Trade("a", "rates", ((0, 1), (1, 2)), ((0, 1, -1),))
        risk = batch_report(tape, [trade], 0.5)
        self.assertAlmostEqual(risk.current_full, math.sqrt(20))
        self.assertAlmostEqual(risk.current_reduced, math.sqrt(8))
        self.assertAlmostEqual(risk.stressed_reduced, math.sqrt(32))
        self.assertAlmostEqual(risk.stressed_metric, 2 * math.sqrt(20))
        self.assertAlmostEqual(risk.desk_contributions["rates"], risk.stressed_metric)

    def test_attribution_equal_weight_at_tied_boundary(self):
        shocks = ((-4, 0), (-2, -2), (0, 0))
        tape = Tape((10, 10), frozenset({0, 1}), shocks, shocks)
        book = [Trade("a", "a", ((0, 1),)), Trade("b", "b", ((1, 1),))]
        risk = batch_report(tape, book, 0.75)
        self.assertEqual(risk.desk_contributions, {"a": 3, "b": 1})

    def test_hedge_allocation(self):
        shocks = ((-2,), (2,))
        tape = Tape((10,), frozenset({0}), shocks, shocks)
        risk = batch_report(tape, [Trade("a", "long", ((0, 3),)),
                                   Trade("b", "hedge", ((0, -1),))], 0.5)
        self.assertEqual(risk.desk_contributions, {"long": 6, "hedge": -2})

    def test_amendment_and_rollback(self):
        shocks = ((-2,), (2,))
        tape = Tape((10,), frozenset({0}), shocks, shocks)
        engine = Engine(tape, 0.5)
        original = Trade("a", "old", ((0, 3),))
        engine.apply([original])
        before = engine.report()
        with self.assertRaises(ValueError):
            engine.apply([Trade("a", "new", ((0, 1),)),
                          Trade("b", "bad", ((9, 1),))])
        self.assertEqual(before, engine.report())
        amended = Trade("a", "new", ((0, 1),))
        engine.apply([amended])
        self.assertEqual(engine.report(), batch_report(tape, [amended], 0.5))
        self.assertEqual(before.desk_contributions, {"old": 6})
        engine.apply(removes=["a"])
        self.assertEqual(engine.report().desk_contributions, {})

    def test_zero_reduced_risk_policy(self):
        tape = Tape((10,), frozenset({0}), ((0,), (0,)), ((-1,), (1,)))
        with self.assertRaises(ValueError):
            batch_report(tape, [Trade("a", "a", ((0, 1),))], 0.5)
        self.assertEqual(batch_report(tape, [], 0.5).stressed_metric, 0)
