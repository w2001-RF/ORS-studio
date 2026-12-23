# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `metaheuristic` solver backed by the optional mealpy package: TLBO, WOA, GWO, PSO, L-SHADE, SMA, HHO,
  ABC, EO and AEO, with continuous, integer and binary variables, penalty constraints, live convergence
  and cancellation. Registered only when mealpy is installed.
  - Permutation modes: `tsp` (closed or open), m-machine `flow_shop` (makespan), single-machine
    `weighted_tardiness` and `qap`, scored by fixed numpy code. The best permutation is polished by an
    iterated local search (swap, 2-opt and insertion moves with double-bridge kicks); set
    `"local_search": false` to see the raw mealpy result.
  - `"compare": [...]` runs several algorithms on the same problem and returns a ranked comparison table, with
    one convergence curve per algorithm in the monitor.
  - The agent picks `metaheuristic` for flow shops with 3+ machines, weighted tardiness, quadratic assignment and
    very large TSPs, and when the user names a nature-inspired algorithm or asks for a comparison.
  - CI installs mealpy on Linux (Python 3.10, 3.13) and Windows (3.13) and runs these tests.
- Open-source project files: MIT license, contributing guide, code of conduct, security policy, issue and pull
  request templates, CI workflow and `pyproject.toml` packaging (`pip install -e ".[dev]"`, `or-studio` command).
- Property-based tests (`tests/test_properties.py`, Hypothesis) comparing knapsack, assignment, TSP and
  transportation with brute force on small instances, and `compile_expr` with `compile_batch`; plus symbolic
  checks (`tests/test_symbolic.py`): a z3 proof of the 2-opt move delta, z3 as an exact optimiser for knapsack and
  assignment, and a CrossHair-backed property.
- Software-engineering and DevOps scenario tests (`tests/test_devops_scenarios.py`), each checked against an
  independently computed optimum.

### Changed
- `knapsack` infers `precision` from the decimals of the capacity and weights, so decimal weights give an exact
  optimum. An explicit `precision` that is too low rounds weights up and the capacity down and returns
  `"feasible"` instead of `"optimal"`. Negative weights are rejected.
- `requirements.txt` no longer installs the optional `cupy-cuda12x` and `maturin` packages.

### Fixed
- `knapsack` could exceed the capacity with decimal weights (weights were rounded to the nearest integer).
- `tsp` heuristic looped forever on asymmetric distance matrices: the 2-opt and annealing move cost ignored the
  reversed arcs inside the segment (Python and Rust).
- `tsp` with 2 cities reported `2 * D[0][1]` instead of `D[0][1] + D[1][0]`.
- `assignment` returned a forbidden pair as optimal when no complete assignment avoids the forbidden pairs; it now
  returns `"infeasible"`.
- Clear `ValueError`s instead of crashes or silent misreads: negative `knapsack` capacity, `assignment` forbidden
  cells outside the matrix (a negative index used to wrap to the last row or column) or malformed, and empty or
  malformed `tsp` coordinates (an empty list returned an "optimal" empty tour).
- `genetic_algorithm` reported the negated objective for maximisation problems.
- The convergence chart could crash with `Length of values does not match length of index` while a job was
  running. `JobManager.get` now returns a consistent snapshot of the job.

## [1.0.0]

- First version: 22 solvers, threaded job engine, LLM formulation agent with pluggable providers, Streamlit UI,
  CLI and optional Rust kernels.
