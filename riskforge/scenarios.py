"""Reproducible joint scenario generation using only the standard library."""

from dataclasses import dataclass
import math
from random import Random
from statistics import fmean

from riskforge import Tape


@dataclass(frozen=True)
class ScenarioConfig:
    method: str
    count: int = 1000
    days: int = 10
    seed: int = 701
    block_length: int = 5
    shrinkage: float = 0.10
    degrees_of_freedom: float = 5.0
    ewma_decay: float = 0.94


@dataclass(frozen=True)
class NamedStress:
    name: str
    shocks: tuple[float, ...]


METHODS = ("historical", "block", "gaussian", "student-t", "filtered")


def validate_history(history):
    rows = tuple(tuple(row) for row in history)
    if len(rows) < 2 or not rows[0]:
        raise ValueError("History requires at least two nonempty rows")
    width = len(rows[0])
    if any(len(row) != width or any(not math.isfinite(x) for x in row) for row in rows):
        raise ValueError("History must be rectangular and finite")
    return rows


def sum_rows(rows, width):
    return tuple(math.fsum(row[i] for row in rows) for i in range(width))


def rolling_shocks(history, days):
    """Return all overlapping windows in chronological order."""
    rows = validate_history(history)
    if not isinstance(days, int) or not 1 <= days <= len(rows):
        raise ValueError("Invalid rolling window")
    return tuple(sum_rows(rows[end-days:end], len(rows[0]))
                 for end in range(days, len(rows) + 1))


def mean_covariance(rows, shrinkage):
    """Sample covariance with diagonal-target shrinkage."""
    width = len(rows[0])
    means = tuple(fmean(row[i] for row in rows) for i in range(width))
    deviations = tuple(tuple(x - mean for x, mean in zip(row, means, strict=True))
                       for row in rows)
    covariance = [[0.0] * width for _ in range(width)]
    for i in range(width):
        for j in range(i + 1):
            entry = math.fsum(row[i] * row[j] for row in deviations) / (len(rows) - 1)
            if i != j:
                entry *= 1 - shrinkage
            covariance[i][j] = covariance[j][i] = entry
    return means, covariance


def cholesky_psd(matrix):
    """Factor a symmetric PSD covariance, allowing zero-variance directions."""
    width = len(matrix)
    lower = [[0.0] * width for _ in range(width)]
    diagonal_scale = max(abs(matrix[i][i]) for i in range(width))
    tolerance = diagonal_scale * 1e-12
    for i in range(width):
        for j in range(i + 1):
            residual = matrix[i][j] - math.fsum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if residual < -tolerance:
                    raise ValueError("Covariance is not positive semidefinite")
                lower[i][j] = math.sqrt(max(residual, 0.0))
            elif lower[j][j] > 0:
                lower[i][j] = residual / lower[j][j]
            elif abs(residual) > tolerance:
                raise ValueError("Singular covariance has an inconsistent pivot")
    return lower


def parametric_shocks(rows, config, rng):
    means, covariance = mean_covariance(rows, config.shrinkage)
    lower = cholesky_psd(covariance)
    width = len(means)
    horizon_scale = math.sqrt(config.days)
    result = []
    for _ in range(config.count):
        normal = tuple(rng.gauss(0, 1) for _ in range(width))
        scale = horizon_scale
        if config.method == "student-t":
            df = config.degrees_of_freedom
            chi_square = rng.gammavariate(df / 2, 2)
            # Common scale preserves multivariate tail dependence.
            scale *= math.sqrt((df - 2) / chi_square)
        result.append(tuple(
            means[i] * config.days
            + scale * math.fsum(lower[i][j] * normal[j] for j in range(i + 1))
            for i in range(width)
        ))
    return tuple(result)


def block_shocks(rows, config, rng):
    result = []
    for _ in range(config.count):
        path = []
        while len(path) < config.days:
            start = rng.randrange(len(rows) - config.block_length + 1)
            path.extend(rows[start:start + config.block_length])
        result.append(sum_rows(path[:config.days], len(rows[0])))
    return tuple(result)


def ewma_residuals(rows, decay):
    """Filter sequentially using variance known before each observation."""
    width = len(rows[0])
    # The first observation initializes the variance and is excluded from sampling.
    variance = [max(x * x, 1e-24) for x in rows[0]]
    residuals = []
    for row in rows[1:]:
        residuals.append(tuple(x / math.sqrt(v) for x, v in zip(row, variance, strict=True)))
        for i in range(width):
            variance[i] = max(decay * variance[i] + (1 - decay) * row[i] ** 2, 1e-24)
    return tuple(residuals), tuple(variance)


def filtered_shocks(rows, config, rng):
    residuals, terminal = ewma_residuals(rows, config.ewma_decay)
    width = len(terminal)
    result = []
    for _ in range(config.count):
        variance = list(terminal)
        path = []
        for _ in range(config.days):
            innovation = rng.choice(residuals)
            row = tuple(z * math.sqrt(v) for z, v in zip(innovation, variance, strict=True))
            path.append(row)
            for i in range(width):
                variance[i] = max(config.ewma_decay * variance[i]
                                  + (1 - config.ewma_decay) * row[i] ** 2, 1e-24)
        result.append(sum_rows(path, width))
    return tuple(result)


def generate(history, config):
    """Generate horizon shocks from a single dated calibration window."""
    rows = validate_history(history)
    if config.method not in METHODS:
        raise ValueError(f"Unknown scenario method: {config.method}")
    if any(type(value) is not int or value < 1 for value in (config.days, config.count)):
        raise ValueError("Scenario count and horizon must be positive integers")
    if not 0 <= config.shrinkage <= 1:
        raise ValueError("Shrinkage must be in [0, 1]")
    if not 0 < config.ewma_decay < 1:
        raise ValueError("EWMA decay must be in (0, 1)")
    if not math.isfinite(config.degrees_of_freedom) or config.degrees_of_freedom <= 2:
        raise ValueError("Student-t requires finite degrees of freedom above 2")
    rng = Random(config.seed)
    if config.method == "historical":
        return rolling_shocks(rows, config.days)[-config.count:]
    if config.method == "block":
        if type(config.block_length) is not int or not 1 <= config.block_length <= len(rows):
            raise ValueError("Block length exceeds calibration history or is nonpositive")
        return block_shocks(rows, config, rng)
    if config.method == "filtered":
        return filtered_shocks(rows, config, rng)
    return parametric_shocks(rows, config, rng)


def build_tape(horizons, reduced, current_history, stress_history, config):
    """Fit the current and stressed models independently with separate streams."""
    from dataclasses import replace

    if config.days != 10:
        raise ValueError("The liquidity-adjusted engine consumes 10-day scenarios")
    current = generate(current_history, config)
    stressed = generate(stress_history, replace(config, seed=config.seed + 1))
    horizons = tuple(horizons)
    if len(horizons) != len(current[0]) or len(horizons) != len(stressed[0]):
        raise ValueError("Factor metadata does not match both history windows")
    return Tape(horizons, frozenset(reduced), current, stressed)
