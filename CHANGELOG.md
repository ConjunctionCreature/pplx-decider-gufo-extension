# Changelog

All notable changes to this extension. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.1] - 2026-12-08

### Changed

- Requires extension API 0.3.67, the version gufo 0.40.0 reports and the
  only one tested (was "0.3.0 or newer").
- Requests to one server are answered one at a time even if a later gufo
  sends them together.

### Removed

- Unused code copied from gufo's vision encoder: GEMM tuning, plan saving,
  the plan-cache environment variable and the 27B's encoder shape (the 27B
  uses gufo's own encoder).

### Fixed

- `NOTICE` is listed in the manifest and installed with `LICENSE`.
- `tests/bench.py` sends `instructions`, not `question`.
- Nix: `flake.nix` builds gufo 0.40.0 with this extension, and README "Install" now says how (2026-12-08).
- Docs that disagreed with the code or with each other.

## [0.1.0] - 2026-12-07

### Added

- Runs pplx-decider-v1.3 (27B) and pplx-decider-flash-v1.3 on gufo 0.40.0,
  through `gufo decide` and `gufo serve decision`.
- `noul`, `choice`, `score` and `locate` questions, with or without pictures.
- `separate` and `isolated` modes.
- `gufo model install` fetches each model's weights, vision file and
  `locate-span` folder from Hugging Face.
