import unittest

from riskforge.fixture import make_fixture


class FixtureTests(unittest.TestCase):
    def test_deterministic_and_valid_amendment_stream(self):
        args = (701, 12, 60, 20, 25)
        sample = make_fixture(*args)
        self.assertEqual(sample, make_fixture(*args))
        self.assertNotEqual(sample, make_fixture(702, *args[1:]))
        tape, initial, stream = sample
        self.assertEqual(len(tape.current), 60)
        self.assertEqual(len(tape.stressed[0]), 12)
        book = {trade.trade_id for trade in initial}
        for upserts, removes in stream:
            for trade_id in removes:
                book.remove(trade_id)
            book.update(trade.trade_id for trade in upserts)
        self.assertEqual(len(book), 20)
