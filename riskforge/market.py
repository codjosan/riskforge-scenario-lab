"""Synthetic rates, FX and volatility history and named stress scenarios."""

from dataclasses import dataclass
from random import Random

from riskforge.scenarios import NamedStress


@dataclass(frozen=True)
class Factor:
    name: str
    horizon: int
    daily_scale: float
    stress_loading: float


FACTORS = (
    Factor("USD_2Y", 10, 0.00045, 1.00),
    Factor("USD_10Y", 20, 0.00055, 0.90),
    Factor("GBP_2Y", 10, 0.00048, 0.78),
    Factor("GBP_10Y", 20, 0.00060, 0.75),
    Factor("EUR_2Y", 10, 0.00042, 0.72),
    Factor("EUR_10Y", 20, 0.00050, 0.80),
    Factor("GBPUSD", 10, 0.0057, -0.35),
    Factor("EURUSD", 10, 0.0051, -0.28),
    Factor("GBPUSD_VOL", 40, 0.0035, 0.65),
    Factor("EURUSD_VOL", 40, 0.0030, 0.60),
    Factor("GBP_USD_BASIS", 60, 0.00014, 0.55),
    Factor("USD_SWAP_SPREAD", 120, 0.00017, 0.43),
)
REDUCED = frozenset({0, 1, 2, 4, 6, 7, 8, 10})

STRESSES = (
    NamedStress("parallel_rates_selloff", (0.012,) * 6 + (0.0,) * 6),
    NamedStress("curve_steepener", (-0.004, 0.008) * 3 + (0.0,) * 6),
    NamedStress("usd_rally_and_vol_spike",
                (0.002, 0.003, 0.001, 0.002, 0.001, 0.002,
                 -0.08, -0.065, 0.07, 0.05, -0.0015, 0.002)),
    NamedStress("funding_basis_dislocation", (0.0,) * 10 + (-0.006, 0.004)),
)


def generate_history(seed, days, stressed=False):
    """Produce synchronized daily additive changes, with clustered volatility."""
    if type(days) is not int or days < 2:
        raise ValueError("At least two daily rows are required")
    rng = Random(seed)
    elevated = False
    rows = []
    for _ in range(days):
        if elevated:
            elevated = rng.random() < 0.93
        else:
            elevated = rng.random() < (0.11 if stressed else 0.025)
        scale = (1.55 if stressed else 1.0) * (1.9 if elevated else 1.0)
        common = rng.gauss(0, 1)
        if rng.random() < (0.07 if stressed else 0.012):
            common += rng.uniform(2.5, 5.0) * rng.choice((-1, 1))
        rates = rng.gauss(0, 1)
        fx = rng.gauss(0, 1)
        rows.append(tuple(
            factor.daily_scale * scale * (
                factor.stress_loading * common
                + (0.50 * rates if i < 6 else 0.35 * fx)
                + rng.gauss(0, 0.60)
            )
            for i, factor in enumerate(FACTORS)
        ))
    return tuple(rows)
