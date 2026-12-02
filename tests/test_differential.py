import math
from random import Random
import unittest

from riskforge import Engine, Tape, Trade, batch_report
from riskforge.fixture import make_fixture
from riskforge.lab import convergence, run_named_stresses
from riskforge.market import generate_history
from riskforge.scenarios import NamedStress


class DifferentialAndEdgeTests(unittest.TestCase):
    def assertReportsClose(self, actual, expected):
        for field in ("current_full", "current_reduced", "stressed_reduced", "stressed_metric"):
            self.assertTrue(
                math.isclose(getattr(actual, field), getattr(expected, field), rel_tol=1e-9, abs_tol=1e-7),
                msg=f"Mismatch in {field}: {getattr(actual, field)} != {getattr(expected, field)}",
            )
        self.assertEqual(actual.desk_contributions.keys(), expected.desk_contributions.keys())
        for desk, val in expected.desk_contributions.items():
            self.assertTrue(
                math.isclose(actual.desk_contributions[desk], val, rel_tol=1e-9, abs_tol=1e-7),
                msg=f"Mismatch in desk {desk}: {actual.desk_contributions[desk]} != {val}",
            )

    def test_cross_factor_shocks_and_near_offsetting_desks(self):
        tape = Tape(
            horizons=(10, 40, 120),
            reduced=frozenset({0, 1}),
            current=(
                (0.02, -0.03, 0.01),
                (-0.04, 0.05, -0.02),
                (0.01, 0.02, -0.01),
                (-0.01, -0.01, 0.03),
            ),
            stressed=(
                (0.05, -0.06, 0.02),
                (-0.08, 0.09, -0.04),
                (0.02, 0.03, -0.02),
                (-0.02, -0.02, 0.05),
            ),
        )
        book = [
            Trade("T1", "alpha", ((0, 1_000_000.0), (1, 500_000.0), (2, 250_000.0)), ((0, 1, -15_000_000.0), (1, 2, 10_000_000.0))),
            Trade("T2", "beta", ((0, -999_999.5), (1, -500_000.25), (2, -250_000.0)), ((0, 1, 15_000_000.0),)),
            Trade("T3", "zero_desk", ()),
        ]
        rep_batch = batch_report(tape, book, confidence=0.75)
        eng = Engine(tape, confidence=0.75)
        eng.apply(book)
        rep_inc = eng.report()
        self.assertReportsClose(rep_inc, rep_batch)
        self.assertIn("zero_desk", rep_inc.desk_contributions)
        self.assertEqual(rep_inc.desk_contributions["zero_desk"], 0.0)
        self.assertAlmostEqual(sum(rep_inc.desk_contributions.values()), rep_inc.stressed_metric, places=9)

    def test_randomized_differential_stream(self):
        for seed in (101, 202, 303):
            with self.subTest(seed=seed):
                rng = Random(seed)
                tape, initial, stream = make_fixture(seed, factors=10, scenarios=48, trades=24, amendments=35)
                eng = Engine(tape, confidence=0.9)
                eng.apply(initial)
                book = {t.trade_id: t for t in initial}
                self.assertReportsClose(eng.report(), batch_report(tape, book.values(), confidence=0.9))

                for upserts, removes in stream:
                    eng.apply(upserts, removes)
                    for tid in removes:
                        del book[tid]
                    for t in upserts:
                        book[t.trade_id] = t
                    self.assertReportsClose(eng.report(), batch_report(tape, book.values(), confidence=0.9))

                # Random desk migration, mixed-size amendments, zero-exposure trades, and rollback
                desks = ("desk-0", "desk-1", "desk-2", "desk-empty")
                for step in range(25):
                    existing = list(book.keys())
                    rem_count = rng.randint(0, min(3, len(existing)))
                    rem_ids = tuple(rng.sample(existing, rem_count))
                    ups = []
                    for u in range(rng.randint(0, 4)):
                        if existing and rng.random() < 0.5:
                            tid = rng.choice([x for x in existing if x not in rem_ids] or [f"NEW-{seed}-{step}-{u}"])
                        else:
                            tid = f"NEW-{seed}-{step}-{u}"
                        if any(x.trade_id == tid for x in ups):
                            continue
                        desk = rng.choice(desks)
                        if desk == "desk-empty":
                            ups.append(Trade(tid, desk))
                        else:
                            ups.append(Trade(
                                tid,
                                desk,
                                ((rng.randrange(10), rng.uniform(-1e5, 1e5)),),
                                ((0, rng.randrange(10), rng.uniform(-1e6, 1e6)),),
                            ))
                    snap = eng.report()
                    # Trigger atomic rollback on invalid batch
                    with self.assertRaises(ValueError):
                        eng.apply(ups + [Trade("INVALID", "desk-0", ((99, 1.0),))], rem_ids)
                    self.assertEqual(eng.report(), snap)

                    # Apply valid batch
                    eng.apply(ups, rem_ids)
                    for tid in rem_ids:
                        del book[tid]
                    for t in ups:
                        book[t.trade_id] = t
                    self.assertReportsClose(eng.report(), batch_report(tape, book.values(), confidence=0.9))

    def test_validation_guards(self):
        tape = Tape((10,), frozenset({0}), ((-1.0,), (1.0,)), ((-2.0,), (2.0,)))
        eng = Engine(tape)
        with self.assertRaises(ValueError):
            eng.apply([Trade("T1", "d1", gamma=((0, 0, 1.0),)), Trade("T1", "d1")])
        with self.assertRaises(ValueError):
            eng.apply([Trade("T1", "d1", gamma=((1, 0, 1.0),))])
        with self.assertRaises(ValueError):
            eng.apply([Trade("T1", "d1")], removes=["UNKNOWN"])
        with self.assertRaises(ValueError):
            run_named_stresses([Trade("T1", "d1")], [NamedStress("s1", (1.0,)), NamedStress("s1", (2.0,))])
        cur = generate_history(11, 30)
        st = generate_history(12, 30, stressed=True)
        with self.assertRaises(ValueError):
            convergence([Trade("T1", "d1")], cur, st, (10, 10), (1, 2), 0.9)
        with self.assertRaises(ValueError):
            convergence([Trade("T1", "d1")], cur, st, (10, 20), (1, 1), 0.9)
