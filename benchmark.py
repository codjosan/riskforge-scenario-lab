import argparse
import math
import platform
from time import perf_counter

from riskforge import Engine, batch_report
from riskforge.fixture import make_fixture


def verify(actual, expected):
    for field in ("current_full", "current_reduced", "stressed_reduced", "stressed_metric"):
        if not math.isclose(getattr(actual, field), getattr(expected, field),
                            rel_tol=1e-8, abs_tol=1e-6):
            raise AssertionError(field)
    if actual.desk_contributions.keys() != expected.desk_contributions.keys():
        raise AssertionError("desk keys")
    for desk, value in expected.desk_contributions.items():
        if not math.isclose(actual.desk_contributions[desk], value,
                            rel_tol=1e-8, abs_tol=1e-6):
            raise AssertionError(f"desk attribution: {desk}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--seed", type=int, default=701)
    args = parser.parse_args()
    dimensions = (12, 96, 45, 8) if args.size == "smoke" else (32, 512, 340, 32)
    tape, initial, stream = make_fixture(args.seed, *dimensions)
    print(platform.platform(), platform.python_version(), args.seed, dimensions, len(stream))

    start = perf_counter()
    book = {trade.trade_id: trade for trade in initial}
    expected = [batch_report(tape, book.values())]
    for upserts, removes in stream:
        for trade_id in removes:
            del book[trade_id]
        book.update((trade.trade_id, trade) for trade in upserts)
        expected.append(batch_report(tape, book.values()))
    batch_seconds = perf_counter() - start

    start = perf_counter()
    engine = Engine(tape)
    engine.apply(initial)
    actual = [engine.report()]
    for upserts, removes in stream:
        engine.apply(upserts, removes)
        actual.append(engine.report())
    incremental_seconds = perf_counter() - start

    for actual_report, expected_report in zip(actual, expected, strict=True):
        verify(actual_report, expected_report)
    print(f"batch={batch_seconds:.3f}s incremental={incremental_seconds:.3f}s "
          f"speedup={batch_seconds / incremental_seconds:.2f}x reports={len(expected)}")


if __name__ == "__main__":
    main()
