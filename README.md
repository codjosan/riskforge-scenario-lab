# RiskForge Scenario Lab

RiskForge Scenario Lab is a deterministic Python 3.11+ market-risk engine and scenario simulation toolkit built exclusively with the Python standard library. It provides delta-gamma portfolio revaluation across liquidity horizons, expected shortfall (ES) calculation with fractional boundary weights and tied-scenario attribution, an incremental book amendment engine, and multi-method scenario generation.

## Project Structure

```text
riskforge/
├── __init__.py       # Core data structures (Tape, Trade, Report), ES, batch_report, and incremental Engine
├── fixture.py        # Deterministic synthetic tape and trade amendment stream generator
├── lab.py            # Scenario comparison, named stress evaluation, convergence diagnostics, and CLI
├── market.py         # Synthetic Rates, FX, Volatility, and Basis factor definitions and history generator
└── scenarios.py      # Historical, moving-block bootstrap, Gaussian, Student-t, and EWMA filtered generators
tests/
├── test_acceptance.py    # Core valuation, liquidity-horizon ES, tie-handling, and atomic rollback tests
├── test_differential.py  # Cross-factor shock, near-offsetting desk, and randomized differential tests
├── test_fixture.py       # Fixture determinism and amendment stream integrity tests
├── test_lab.py           # Scenario comparison, named stress, and convergence diagnostic tests
└── test_scenarios.py     # Generator reproducibility, covariance shrinkage, and EWMA filter tests
benchmark.py              # Performance and accuracy verification comparing batch vs. incremental Engine
scenario_benchmark.py     # Standalone throughput and distribution diagnostics for scenario generators
```

## Requirements

- Python 3.11 or newer
- Standard library only (no external packages required)

## Running the Study & Scripts

Run all commands from the project root directory.

### 1. Scenario & Stress Study CLI
Run the multi-desk Rates/FX/Volatility/Basis portfolio across all scenario methods and deterministic named stresses:

```bash
python -m riskforge.lab --count 1000 --days 750 --seed 701 --confidence 0.975
```

### 2. Engine Incremental vs. Batch Benchmark
Verify numerical equivalence between the batch reference path and the incremental `Engine` while measuring execution speedup:

```bash
python benchmark.py --size smoke --seed 701
python benchmark.py --size full --seed 701
```

### 3. Scenario Generator Throughput & Diagnostics
Measure generation runtime and summary statistics across all five scenario methods:

```bash
python scenario_benchmark.py --count 1000 --days 750 --seed 701
```

## Running Tests

Execute the full unit and differential test suite with `unittest`:

```bash
python -m unittest discover -s tests -v
```

Run individual test modules:

```bash
python -m unittest discover -s tests -p "test_acceptance.py" -v
python -m unittest discover -s tests -p "test_differential.py" -v
python -m unittest discover -s tests -p "test_scenarios.py" -v
python -m unittest discover -s tests -p "test_lab.py" -v
python -m unittest discover -s tests -p "test_fixture.py" -v
```
