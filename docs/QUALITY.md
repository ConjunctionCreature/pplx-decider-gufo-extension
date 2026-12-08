# Quality

**On both models, gufo gives Perplexity's answers and refusals to every
request in the tests, except on an edge: a choice between two options
Perplexity scores exactly the same (one request on the 27B, two on Flash), and
a locate span scored within 0.03 of the 0.5 cut-off (two on the 27B, two on
Flash). Some numbers sit more than 0.02 from Perplexity's (largest 0.090 on
the 27B and 0.072 on Flash, both locate span scores), so those sections
pass with changed confidence. gufo's numbers are bit-identical from run to run. Against
Perplexity's code run on the CPU instead of the GPU, Flash gives the same
answer on 148 of 149 requests.**
[Fidelity](fidelity.md) · [Benchmarks](BENCHMARKS.md) · [Tests](../tests/README.md) · [Conformance](CONFORMANCE.md)

## Reference

Perplexity's `pplx_decider` package 0.5.0 (torch 2.14.0, transformers 5.17.0),
bf16, on each model's original checkpoint. It is a different program from
gufo, with its own tokenizer, image processing and arithmetic, so it is an
independent reference. Every expected answer in `tests/fixtures/cases/` came
from it on the GPU (ROCm, the same Strix Halo); `tests/README.md` ("Where the
expected answers came from") has the model copies used.

gufo's extension guide asks for a CPU reference too. Perplexity's code was run
again on the CPU, on Flash only, for most of the same requests: "Against the
CPU" below. It ran in bf16, not the package's CPU default of fp32: fp32 does not fit
on the test machine. Flash's weights alone take about 18 GB in fp32; a run with
everything else on the machine stopped and a 23 GB memory cap (of 31.7 GB)
loaded them and then ran out of memory on its first request (2026-12-08). So
the run changes the precision too, not only the device.

The 27B's locate and short-request answers came from a copy of the model with
an older `tokenizer.json` (the one Perplexity's locate code accepts; see
`tests/README.md`). Token counts match gufo's, but treat those gaps as
approximate.

## Tolerances

The rules for "the same answer" are in `tests/README.md` ("What counts as the
same answer"). In short: question names, token counts and passes exactly
equal; each probability, confidence and span score within 0.02; a score
(the probability-weighted level) within 0.02 for each step between levels; the
chosen option equal unless Perplexity's top two are within 0.04; a locate span
may be missing or extra only if its score is within 0.05 of the 0.5 cut-off.
A number outside its tolerance, a near tie that picked the other option, or a
span near the cut-off on the other side is a gap the rules allow, and the test
prints each one; any other different answer or refusal is a failure.

gufo gives the same numbers every time: three runs of every case on each model
(2026-12-07 and 2026-12-08) were bit-identical. So every gap below is a real
difference between the two programs, not noise.

## Results

`tests/run.py --image` with the extension installed into gufo 0.40.0's
runtime image as a module, the Q8_0-bf16out file of each model, every case,
through both `gufo decide` and `gufo serve decision`. Measured 2026-12-08,
extension commit `bce7d78` (version 0.1.1). Earlier commits gave byte-identical
answers in four runs on 2026-12-07 and 2026-12-08.

| Model | Checks | Pass | Pass, changed confidence | Fail |
| --- | ---: | ---: | ---: | ---: |
| pplx-decider-v1.3 | 13 | 8 | 5 | 0 |
| pplx-decider-flash-v1.3 | 13 | 7 | 6 | 0 |

The sections with changed confidence, how far each kind of number drifts, and every
answer the near-tie rules changed are in `tests/README.md` ("Changed confidence").

## Against the CPU

Flash only, 161 distinct requests (most of the 175 cases in the tests). gufo's
answers from the run above, judged with the same rules against Perplexity's
code on the CPU:

| Result | Requests |
| --- | ---: |
| Same answers or the same refusal, every number within 0.02 | 133 |
| Same answers, some numbers further (largest 0.086, a locate span score) | 15 |
| Different | 1 |
| gufo's own refusal, nothing to compare (GIF, BMP, TIFF; locate without `--decider-locate`) | 12 |

The different one is "locate cache places": the CPU returns the span "Top
Crown, the highest fork" at 0.57, and gufo leaves it out. Perplexity's code on
the GPU leaves it out too.

Perplexity's code on the CPU and on the GPU, compared with each other, give a
different answer on 4 of the same 161 requests, all on an edge: a choice where
the GPU has an exact tie between the top two, and locate spans near the 0.5
cut-off. Their numbers differ too: locate span scores by up to 0.063, other
numbers by up to 0.035. So Perplexity's own code moves further than 0.02 just
by changing device, and locate span scores are the least exact numbers in
either program.

## Not covered

- The 27B against a CPU reference: Perplexity's code needs about 54 GB of
  memory for it on the CPU, and the test machine leaves the CPU about 30 GB
  (the rest of its 128 GB is set aside for the GPU).
- Cancellation. gufo 0.40.0's decision interface has no way to stop a request
  that has started, so no decision extension can. Measured on Flash and on
  gufo's own d1-Omni-2B: a request whose client hung up ran to the end, and the
  next request waited for it.
- Other GPUs, Windows, and gufo's Nix package. Only Linux on gfx1151 is
  claimed.
- Model files smaller than Q8_0-bf16out. They drift further, and nothing holds
  them to these rules.
