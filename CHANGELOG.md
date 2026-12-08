# Changelog

All notable changes to this extension. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-07

### Added

- Runs pplx-decider-v1.3 (27B) and pplx-decider-flash-v1.3 on gufo 0.40.0,
  through `gufo decide` and `gufo serve decision`.
- `noul`, `choice`, `score` and `locate` questions, with or without pictures.
- `separate` and `isolated` modes.
- `gufo model install` fetches each model's weights, vision file and
  `locate-span` folder from Hugging Face.
