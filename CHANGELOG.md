# Changelog

All notable changes to this extension. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.2] - 2026-12-09

### Fixed

- A locate score that is not a number now fails the request with an error,
  as yes/no, choice and score answers already did, instead of being sorted.
- A model file whose `output_norm.weight` is not float32 is refused at load
  (`not float32: output_norm.weight`) instead of being read as float32.

### Changed

- Less GPU memory: at `--context` 32768, 1.4 to 2.9 GB less on Flash and
  2.4 to 5.7 GB less on the 27B, the most with `--decider-locate`. Answers
  are unchanged, bit for bit.
- Faster on short prompts: on Flash, 8 questions about a 117-token text take
  0.36 s instead of 0.54 s. Passes longer than 128 tokens are unchanged.
  Answers are unchanged, bit for bit.
- Closer to Perplexity's answers on 8-bit (Q8_0) files without the locate
  adapter: on Flash Q8_0, 14 numbers are more than 0.02 from Perplexity's
  instead of 23 (locate scores aside), and long prompts are about 1% faster.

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
