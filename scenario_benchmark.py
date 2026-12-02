"""Standalone throughput and distribution diagnostics for all generators."""

import argparse
import json
from statistics import fmean, stdev
from time import perf_counter

from riskforge.market import FACTORS, REDUCED, generate_history
from riskforge.scenarios import METHODS, ScenarioConfig, build_tape


def run(count, days, seed):
    current = generate_history(seed, days)
    stressed = generate_history(seed + 1, days, stressed=True)
    horizons = tuple(factor.horizon for factor in FACTORS)
    records = []
    for method in METHODS:
        start = perf_counter()
        tape = build_tape(horizons, REDUCED, current, stressed,
                          ScenarioConfig(method, count=count, seed=seed))
        elapsed = perf_counter() - start
        current_gbp = tuple(row[6] for row in tape.current)
        stress_gbp = tuple(row[6] for row in tape.stressed)
        records.append({
            "method": method,
            "seed": seed,
            "calibration_days_per_window": days,
            "scenarios_per_window": len(tape.current),
            "elapsed_seconds": round(elapsed, 6),
            "gbpusd_current_mean": fmean(current_gbp),
            "gbpusd_current_std": stdev(current_gbp),
            "gbpusd_stressed_std": stdev(stress_gbp),
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--days", type=int, default=750)
    parser.add_argument("--seed", type=int, default=701)
    args = parser.parse_args()
    if min(args.count, args.days - 9) < 2:
        parser.error("At least two scenarios and eleven daily rows are required")
    print(json.dumps(run(args.count, args.days, args.seed), indent=2))


if __name__ == "__main__":
    main()
