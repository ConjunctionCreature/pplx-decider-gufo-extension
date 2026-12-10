# Conformance

gufo asks every extension to keep evidence of what it has proven
(`docs/internal/extension-conformance.md` in gufo). This page lists each
point for version 0.1.2, on gufo 0.40.0 or newer, Linux, `gfx1151`, and what shows it.
Gaps and failures stay in the table.

| gufo asks for | State | Evidence |
| --- | --- | --- |
| Pinned revisions, model files and settings | done | gufo's runtime image by digest, the extension commit, and the reference package's version in [QUALITY.md](QUALITY.md) and [BENCHMARKS.md](BENCHMARKS.md); model file hashes in `models.lock.json` |
| Registration | done | `gufo diagnose --section extensions` lists `pplx_decider`; `tests/run.py` checks it names a clean commit of this repo |
| Public headers only | partial | `gufo extension install` builds the extension against the headers an installed gufo ships, not gufo's source tree (the module path below). gufo's `check-extension-api` checks changes to gufo's own headers, so it has nothing to check here. 12 of the headers used are under `experimental/` and `families/`: allowed, but gufo promises nothing about them (`docs/extension-api.md`, "Versions"), so a gufo update can break the build or change behaviour. Every extension is rebuilt on a gufo update anyway; this one also needs its tests rerun |
| Probes without a GPU | done | ctest `pplx_decider.no_gpu` on a `cpu-test` build: the provider is listed, unavailable, reason "requires hip" |
| Advertised IDs and no ambiguous selection | done | provider `pplx-decider`, model IDs `pplx-decider-v1.3` and `pplx-decider-flash-v1.3`; gufo's `sharedKeys` report lists no other decision provider for `gguf:qwen35` |
| Option types | done | gufo's CMake configure checks every manifest option (type, commands, providers, no core-owned names) and passed in the `cpu-test` and `gpu-test` builds |
| Excluded keys | not checked | needs a gufo build that finds the extension but leaves it out |
| Unsupported inputs refused | done | `tests/fixtures/cases/refused.jsonl` and the GIF, BMP and TIFF cases: refused with a reason, exit status 2 or HTTP 400 |
| Real inference through the API | done | every case through `gufo decide` and `/v1/systemone`, both models, pictures included ([QUALITY.md](QUALITY.md)) |
| Streaming | not advertised | decisions answer in one response |
| Batching | measured | requests sent together are answered one after another ([BENCHMARKS.md](BENCHMARKS.md)) |
| Cancellation | not supported by gufo | gufo 0.40.0's decision interface (`Decide()`, `include/gufo/ext/decision.hpp`) has no way to cancel, so no decision extension can stop early. Measured 2026-12-08 on Flash and on gufo's own d1-Omni-2B (LFM3 extension 0.8.0): a request whose client hung up ran to the end, and the next request waited for it. gufo's guide lists no cancellation for decisions |
| Error recovery | done | after each refusal the server answers a good request (`tests/run.py`) |
| Repeatability | done | four runs of every case on each model, 2026-12-07 and 2026-12-08, across commits f9da109 to bce7d78: every number bit-identical |
| Independent numerical reference | partial | Perplexity's `pplx_decider` 0.5.0 on the GPU for both models. On the CPU for Flash only, and in bf16 rather than the package's CPU default of fp32 (fp32 ran out of memory on the test machine with a 23 GB cap, 2026-12-08). The 27B needs more memory than the test machine leaves the CPU |
| Limits and performance published | done | README "Known gaps", [QUALITY.md](QUALITY.md) "Not covered", [BENCHMARKS.md](BENCHMARKS.md) |

## Install paths

| Path | Promised | Tested |
| --- | --- | --- |
| Module, `gufo extension install` into gufo's runtime image | yes (README "Install") | `tests/run.py --image`, both models, 2026-12-09 (`536ab78`, 0.1.2): no failures |
| Native Linux CMake, `-DGUFO_EXTENSION_DIRS` | no | 2026-12-08, version 0.1.1: `cpu-test` build, ctest `pplx_decider.no_gpu` passes; `gpu-test` build, ctest `pplx_decider.models` on Flash: 7 pass, 6 pass with changed confidence, 0 fail |
| gufo's Nix package | yes (README "Install") | 2026-12-09: `nix build` of `flake.nix` (gufo's extension template, gufo 0.40.0) at `536ab78` builds, with gufo's binary cache (`gufo.cachix.org`); the built `gufo diagnose --section extensions` lists `pplx_decider` 0.1.2 at that commit, not dirty. It answered the README's example request on Flash on the GPU (`gufo decide`, 91 ms); the full tests have not run through it |
| Windows ZIP | no (Linux only) | no |
