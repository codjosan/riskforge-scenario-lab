"""Scenario comparison, named stress testing, convergence analysis, and CLI."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import math
from statistics import fmean, stdev

from riskforge import Trade, batch_report
from riskforge.market import FACTORS, REDUCED, STRESSES, generate_history
from riskforge.scenarios import METHODS, NamedStress, ScenarioConfig, build_tape


def compare_methods(trades, current_history, stress_history, confidence, count, seed):
    """Compute risk reports on a common trade book using every scenario method."""
    frozen_trades = tuple(trades)
    horizons = tuple(factor.horizon for factor in FACTORS)
    results = []
    for method in METHODS:
        config = ScenarioConfig(method=method, count=count, days=10, seed=seed)
        tape = build_tape(horizons, REDUCED, current_history, stress_history, config)
        report = batch_report(tape, frozen_trades, confidence=confidence)
        results.append({
            "method": method,
            "scenarios": len(tape.current),
            "report": report,
        })
    return results


def run_named_stresses(trades, stresses):
    """Return signed portfolio and desk P&L for deterministic shocks."""
    frozen_trades = tuple(trades)
    stress_list = tuple(stresses)

    seen_names = set()
    width = None
    for s in stress_list:
        if not isinstance(s, NamedStress):
            raise ValueError("Expected NamedStress instances")
        if not isinstance(s.name, str) or not s.name.strip():
            raise ValueError("Stress scenario name must be nonempty")
        if s.name in seen_names:
            raise ValueError(f"Duplicate stress scenario name: {s.name}")
        seen_names.add(s.name)
        shocks = tuple(s.shocks)
        if not shocks:
            raise ValueError("Stress shock vector must be nonempty")
        if width is None:
            width = len(shocks)
        elif len(shocks) != width:
            raise ValueError("Inconsistent shock vector widths across scenarios")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in shocks):
            raise ValueError("Stress shocks must be finite numbers")

    if not stress_list:
        return []

    seen_trade_ids = set()
    active_desks = set()
    parsed_trades = []
    for t in frozen_trades:
        if not isinstance(t, Trade):
            raise ValueError("Expected Trade instances")
        if not isinstance(t.trade_id, str) or not t.trade_id.strip():
            raise ValueError("trade_id must be nonempty")
        if t.trade_id in seen_trade_ids:
            raise ValueError(f"Duplicate trade_id: {t.trade_id}")
        seen_trade_ids.add(t.trade_id)
        if not isinstance(t.desk, str) or not t.desk.strip():
            raise ValueError("desk must be nonempty")
        active_desks.add(t.desk)
        for i, coeff in t.delta:
            if isinstance(i, bool) or not isinstance(i, int) or not (0 <= i < width):
                raise ValueError(f"Invalid delta index: {i}")
            if isinstance(coeff, bool) or not isinstance(coeff, (int, float)) or not math.isfinite(coeff):
                raise ValueError("Delta coefficient must be finite")
        for i, j, coeff in t.gamma:
            if (isinstance(i, bool) or not isinstance(i, int)
                    or isinstance(j, bool) or not isinstance(j, int)
                    or not (0 <= i < width and 0 <= j < width) or i > j):
                raise ValueError(f"Invalid gamma indices: ({i}, {j})")
            if isinstance(coeff, bool) or not isinstance(coeff, (int, float)) or not math.isfinite(coeff):
                raise ValueError("Gamma coefficient must be finite")
        parsed_trades.append(t)

    desks_sorted = sorted(active_desks)
    output = []
    for s in stress_list:
        shocks = tuple(float(x) for x in s.shocks)
        desk_terms = {d: [] for d in desks_sorted}
        for t in parsed_trades:
            terms = desk_terms[t.desk]
            for i, coeff in t.delta:
                terms.append(float(coeff) * shocks[i])
            for i, j, coeff in t.gamma:
                terms.append(float(coeff) * shocks[i] * shocks[j])
        desk_pnl = {d: math.fsum(desk_terms[d]) for d in desks_sorted}
        total_pnl = math.fsum(desk_pnl.values())
        output.append({
            "name": s.name,
            "pnl": total_pnl,
            "desk_pnl": desk_pnl,
        })
    return output


def convergence(trades, current_history, stress_history, counts, seeds, confidence):
    """Estimate finite-simulation variability of the stressed metric."""
    frozen_trades = tuple(trades)
    count_list = tuple(counts)
    seed_list = tuple(seeds)

    if not count_list or any(type(c) is not int or c < 1 for c in count_list):
        raise ValueError("Counts must be nonempty positive integers")
    if len(set(count_list)) != len(count_list):
        raise ValueError("Counts must be unique")
    if len(seed_list) < 2 or any(type(s) is not int for s in seed_list):
        raise ValueError("At least two integer seeds are required")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("Seeds must be distinct")

    horizons = tuple(factor.horizon for factor in FACTORS)
    rows = []
    for method in ("gaussian", "student-t"):
        for count in count_list:
            values = []
            for seed in seed_list:
                config = ScenarioConfig(method=method, count=count, days=10, seed=seed)
                tape = build_tape(horizons, REDUCED, current_history, stress_history, config)
                rep = batch_report(tape, frozen_trades, confidence=confidence)
                values.append(rep.stressed_metric)
            mean_val = fmean(values)
            se_val = stdev(values) / math.sqrt(len(values))
            rows.append({
                "method": method,
                "count": count,
                "values": tuple(values),
                "mean": mean_val,
                "standard_error": se_val,
            })
    return rows


def default_book():
    """Construct a deterministic multi-desk Rates, FX, Volatility, and Basis book."""
    return (
        Trade("RATES-1", "usd_rates", ((0, -45_000_000.0), (1, -120_000_000.0)), ((0, 0, -800_000_000.0), (1, 1, -2_500_000_000.0))),
        Trade("RATES-2", "eu_rates", ((2, -30_000_000.0), (3, -75_000_000.0), (4, -25_000_000.0), (5, -65_000_000.0)), ((3, 5, -900_000_000.0),)),
        Trade("FX-1", "fx_spot", ((6, 18_000_000.0), (7, 14_000_000.0)), ((6, 6, -45_000_000.0), (6, 7, -25_000_000.0))),
        Trade("VOL-1", "fx_options", ((8, 9_500_000.0), (9, 7_500_000.0)), ((6, 8, -30_000_000.0), (8, 8, 22_000_000.0))),
        Trade("BASIS-1", "funding_basis", ((10, 85_000_000.0), (11, -60_000_000.0)), ((10, 11, -1_200_000_000.0),)),
        Trade("HEDGE-1", "macro_hedge", ((1, 35_000_000.0), (6, -6_000_000.0)), ()),
    )


def main():
    parser = argparse.ArgumentParser(description="Run RiskForge scenario and stress study.")
    parser.add_argument("--count", type=int, default=1000, help="Scenario count per window")
    parser.add_argument("--days", type=int, default=750, help="Calibration history length in days")
    parser.add_argument("--seed", type=int, default=701, help="Base random seed")
    parser.add_argument("--confidence", type=float, default=0.975, help="Expected shortfall confidence level")
    args = parser.parse_args()

    current = generate_history(args.seed, args.days, stressed=False)
    stressed = generate_history(args.seed + 1, args.days, stressed=True)
    book = default_book()
    default_cfg = ScenarioConfig(method="historical", count=args.count, days=10, seed=args.seed)

    comparisons = compare_methods(book, current, stressed, args.confidence, args.count, args.seed)
    stresses = run_named_stresses(book, STRESSES)

    payload = {
        "settings": {
            "seed": args.seed,
            "calibration_days": args.days,
            "requested_scenarios": args.count,
            "confidence": args.confidence,
            "block_length": default_cfg.block_length,
            "shrinkage": default_cfg.shrinkage,
            "degrees_of_freedom": default_cfg.degrees_of_freedom,
            "ewma_decay": default_cfg.ewma_decay,
        },
        "methods": [
            {
                "method": row["method"],
                "scenarios": row["scenarios"],
                "report": asdict(row["report"]),
            }
            for row in comparisons
        ],
        "named_stresses": stresses,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
