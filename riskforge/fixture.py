from random import Random

from riskforge import HORIZONS, Tape, Trade


def make_fixture(seed, factors, scenarios, trades, amendments):
    rng = Random(seed)
    horizons = tuple(HORIZONS[i % len(HORIZONS)] for i in range(factors))
    reduced = frozenset(i for i in range(factors) if i % 3 != 2)

    def window(stress):
        rows = []
        for _ in range(scenarios):
            market = rng.gauss(0, 0.055 if stress else 0.026)
            if rng.random() < (0.095 if stress else 0.03):
                market -= rng.uniform(0.02, 0.16)
            rows.append(tuple(
                market * (0.5 + 0.14 * ((i + int(stress)) % 5))
                + rng.gauss(0, 0.024 if stress else 0.015)
                for i in range(factors)
            ))
        return tuple(rows)

    def trade(trade_id):
        delta = tuple((i, rng.uniform(-400_000, 800_000))
                      for i in rng.sample(range(factors), min(4, factors)))
        gamma = []
        for _ in range(2):
            left, right = sorted(rng.choices(range(factors), k=2))
            gamma.append((left, right, rng.uniform(-2e6, 2e6)))
        return Trade(trade_id, f"desk-{rng.randrange(8)}", delta, tuple(gamma))

    tape = Tape(horizons, reduced, window(False), window(True))
    initial = tuple(trade(f"T{i}") for i in range(trades))
    stream = []
    for step in range(amendments):
        index = step % trades
        trade_id = f"T{index}"
        if step % 5 == 0:
            stream.append(((trade(f"N{step}"),), (trade_id,)))
            stream.append(((trade(trade_id),), (f"N{step}",)))
        else:
            stream.append(((trade(trade_id),), ()))
    return tape, initial, tuple(stream)
