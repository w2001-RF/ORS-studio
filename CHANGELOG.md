# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Open-source project files: MIT license, contributing guide, code of conduct, security policy, issue and pull
  request templates, CI workflow and `pyproject.toml` packaging (`pip install -e ".[dev]"`, `or-studio` command).
- Software-engineering and DevOps scenario tests (`tests/test_devops_scenarios.py`), each checked against an
  independently computed optimum.

### Changed
- `requirements.txt` no longer installs the optional `cupy-cuda12x` and `maturin` packages.

### Fixed
- The convergence chart could crash with `Length of values does not match length of index` while a job was
  running. `JobManager.get` now returns a consistent snapshot of the job.

## [1.0.0]

- First version: 22 solvers, threaded job engine, LLM formulation agent with pluggable providers, Streamlit UI,
  CLI and optional Rust kernels.
