import unittest

from riskforge import Trade
from riskforge.lab import compare_methods, convergence, run_named_stresses
from riskforge.market import generate_history
from riskforge.scenarios import METHODS, NamedStress


class LabTests(unittest.TestCase):
    def test_stress_is_signed_and_reconciles(self):
        book = (Trade("a", "rates", ((0, 5),), ((0, 1, 5),)),
                Trade("b", "fx", ((1, -2),)))
        results = run_named_stresses(book, (NamedStress("joint", (-1, 2)),))
        self.assertEqual(results, [{"name": "joint", "pnl": -19,
                                    "desk_pnl": {"rates": -15, "fx": -4}}])

    def test_comparison_schema_and_determinism(self):
        args = ((Trade("a", "rates", ((0, 1_000_000),)),),
                generate_history(7, 90), generate_history(8, 90, stressed=True),
                0.9, 100, 44)
        result = compare_methods(*args)
        self.assertEqual(result, compare_methods(*args))
        self.assertEqual(tuple(row["method"] for row in result), METHODS)
        self.assertEqual([row["scenarios"] for row in result], [81, 100, 100, 100, 100])
        for row in result:
            self.assertAlmostEqual(sum(row["report"].desk_contributions.values()),
                                   row["report"].stressed_metric)

    def test_convergence_grid(self):
        book = (Trade("a", "rates", ((0, 1_000_000),)),)
        current = generate_history(7, 90)
        stress = generate_history(8, 90, stressed=True)
        rows = convergence(book, current, stress, (100, 200), (1, 2, 3), 0.9)
        self.assertEqual([(row["method"], row["count"]) for row in rows],
                         [(method, count) for method in ("gaussian", "student-t")
                          for count in (100, 200)])
        for row in rows:
            self.assertEqual(len(row["values"]), 3)
            self.assertGreaterEqual(row["standard_error"], 0)
