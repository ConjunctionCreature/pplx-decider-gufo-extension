# Changelog

All notable changes to this extension. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-24

### Added

- int4 model files, `pplx-decider-v1.3-int4` and `pplx-decider-flash-v1.3-int4`,
  installed with `gufo model install` and used with the same vision file and
  `locate-span` folder. They make the 27B 1.2 to 1.5 times as fast and Flash
  1.03 to 1.13 times, use less GPU memory, and change more answers (README
  "Test results").
- Benchmarks from gufo's decision benchmark for each of the four models, in
  `docs/<model>/`, shown in gufo's extension catalogue, with gufo's six
  standard examples.
- Tested on gufo 0.45.0.

### Fixed

- `locate` input escaping (`<|locate|>`) now runs in linear time instead of
  quadratic time on repeated tokens.
- Image decoding stops early when the images and state already exceed
  `--context`.
- A picture request that fails partway no longer leaves the next picture
  request reading freed GPU memory.
- Model loading and scoring now check token IDs against the model's
  `output.weight` / `token_embd.weight` vocabulary size.

### Changed

- Faster on the Q8_0-bf16out files too, most on long texts: about 27,500
  tokens take 57 s on the 27B (59 s in 0.1.2) and 11.5 s on Flash (12.6 s).
- Loading refuses a model file or locate adapter whose weights have the wrong
  shape, instead of failing later or reading out of bounds.
- Non-locate requests are capped at 128 questions (matching `locate`), and
  requests are capped at 16 images.

### Removed

- Q4_K, Q5_K and Q6_K model files no longer load. Only Q8_0, BF16 and the
  int4 files are supported.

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
