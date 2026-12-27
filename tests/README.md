# Tests

The how-to guide, `docs/how-to.md`, is the test. Each of its sections ends
with a line naming a file of cases; what each file claims is in
`docs/fidelity.md`, and so are a few more examples the test checks. Each case is
a request a user could send, with the answers Perplexity's own code gave on
each model, `pplx-decider-v1.3` and `pplx-decider-flash-v1.3`. The test sends every case to gufo two ways,
`gufo decide` and `gufo serve decision`, and checks that gufo gives the same
answer. It also checks that each request the guide shows is one of the cases,
and that the answer shown is Perplexity's.

| File | What it holds |
|---|---|
| `fixtures/cases/<section>.jsonl` | one case per line: its name, how gufo is started (`setup`), the request, Perplexity's answer on the 27B (`perplexity`) and on Flash (`flash`), and gufo's refusal reason if gufo refuses it |
| `fixtures/pictures/` | the pictures some cases send; the test puts each in its request as a `data:image/...;base64,` link |
| `run.py` | the end-to-end test |
| `unit_test.cpp` | fast CPU-only C++ unit tests for protocol parsing, locate helpers, image resizing and probing (ctest, below) |
| `w4a4_test.cpp` | GPU unit tests for the int4 kernels against exact CPU math (ctest, below) |
| `half_test.cpp` | GPU unit tests for the 16-bit kernels: the paired gate and up multiply against the two-call one, and the grouped multiply against one call per weight, bit for bit (ctest, below) |
| `no_gpu.cmake` | the check for a gufo built without GPU code (ctest, below) |
| `bench.py` | timing, not a test: `docs/BENCHMARKS.md` |

## Run it

The test needs the Q8_0-bf16out model file, the vision file and the
`locate-span` folder, all for the same model. It reads the model's width from
the model file and checks against that model's answers; it prints which on
its fourth line. The guide and the README show the 27B's answers, so on Flash
their shown numbers are checked against the 27B's answers, and the README's
requests only need an answer to each question.

```sh
uv run tests/run.py --gufo gufo \
  --model pplx-decider-v1.3-Q8_0-bf16out.gguf \
  --mmproj mmproj-pplx-decider-v1.3-BF16.gguf \
  --locate pplx-decider-v1.3/locate-span
```

To test the extension the way the README installs it, as a module in gufo's
image, pass `--image` instead of `--gufo`. The test installs this checkout with
`gufo extension install` into a scratch folder under `/tmp` and runs gufo from
the image with podman; the checkout must have no uncommitted changes, and the
first lines name the image and the commit:

```sh
uv run tests/run.py --image ghcr.io/gufo-org/toolboxes/gufo-runtime@sha256:1a01863b63d4342e5c0f2ca0fc2be33e152421cee1f3f1ffc2b1a37603d25946 \
  --model pplx-decider-v1.3-Q8_0-bf16out.gguf \
  --mmproj mmproj-pplx-decider-v1.3-BF16.gguf \
  --locate pplx-decider-v1.3/locate-span
```

With `--gufo`, the first check is that gufo was built from a commit of this extension with
no uncommitted changes, as `gufo diagnose --section extensions` reports it.
If not, the test prints `FAIL` with the reason and stops with exit 2, so a
result always names the code it tested.

Each guide section prints `pass`, `pass, changed confidence` or `FAIL` and its feature claim on every
run, with what differed underneath. `pass, changed confidence` means no difference beyond what the rules below
allow, but something moved: a number more than 0.02 from Perplexity's,
a near tie that picked the other option, or a span near the cut-off that fell on
the other side. It prints each one, how many, and the largest gap. The test exits 1 only for a
`FAIL`. Three more checks print the same way: the server
gives the same answers as the command line, the server still answers after a
refusal, and the README's examples still get their answers. A section that no
case checked is a `FAIL` too, so a cut-down case file can't pass. With
`--only SETUP`, the sections outside that setup print `not run` instead. If a
model file or picture is missing, the test prints `skipped` and exits with 77;
that is not a pass. The first lines of the output name the gufo binary (by its
sha256) and the model file that were tested.

## With ctest

Built into gufo from source (`-DGUFO_EXTENSION_DIRS=<this repo>` with
`BUILD_TESTING` on), the extension adds these ctest entries:

| gufo build | Entry | What it checks |
|---|---|---|
| `cpu-test` and `gpu-test` | `pplx_decider.unit` | pure-CPU C++ unit tests for `protocol.cpp`, `locate.cpp`, `image.cpp` and `probe.cpp` (no GPU or weights needed) |
| `cpu-test` preset (no GPU code) | `pplx_decider.no_gpu` | gufo lists this extension and reports the `pplx-decider` provider unavailable, with a reason that names the missing GPU support |
| `gpu-test` preset | `pplx_decider.w4a4` | the int4 kernels (`src/w4a4.hip`) give what exact CPU math gives: the rotation and 4-bit rounding at both model widths, and the int4 multiply at tile edges, with and without the gate and the adapter; seconds, no model files |
| `gpu-test` preset | `pplx_decider.half` | the paired feedforward multiply (`HalfMultiplyPair` in `src/half.hip`) gives the same bits as the gate then the SwiGLU up, at tile edges, and the grouped multiply (`HalfMultiplyGroup`) the same bits as one `HalfMultiply` per weight; seconds, no model files |
| `gpu-test` preset | `pplx_decider.models` | `run.py` with that gufo; it reads the model paths from `PPLX_DECIDER_MODEL`, `PPLX_DECIDER_MMPROJ` and `PPLX_DECIDER_LOCATE`, and is skipped without them |

```sh
ctest --test-dir build/cpu-test -R '^pplx_decider\.' -V
PPLX_DECIDER_MODEL=... PPLX_DECIDER_MMPROJ=... PPLX_DECIDER_LOCATE=... \
  ctest --test-dir build/gpu-test -R '^pplx_decider\.' -V
```

## Timing

`bench.py` takes the same model arguments as `run.py`, and `--out FILE` for
the JSON results. It measures; it checks no answers.

## What counts as the same answer

| Part of the answer | Rule |
|---|---|
| question names, order, types | exactly the same |
| `usage`: token counts and the number of passes (`sequences`) | exactly the same |
| probabilities, confidence, span scores | within 0.02 |
| the chosen option | gufo's own most likely option; the same as Perplexity's, unless Perplexity's top two are within 0.04, when either of those two is allowed and prints as `pass, changed confidence` |
| the score | within 0.02 for each step between levels |
| locate spans | the same, except a span scored within 0.05 of the 0.5 cut-off may be missing or extra, and prints as `pass, changed confidence` |
| refusals | exit status 2 or HTTP 400, with the same reason; where Perplexity says "raise max_length", gufo says "raise --context" |

Some requests have no Perplexity refusal to copy, so gufo gives its own
reason, marked `"ours": true` in the case file:

- a few broken requests crash Perplexity's code instead of being refused;
- a locate question sent to a gufo started without `--decider-locate`
  (Perplexity's code always loads the locate adapter);
- a picture in GIF, BMP or TIFF, which Perplexity reads and gufo refuses;
- gufo's request caps (more than 128 questions, more than 16 images, and
  images that exceed `--context` before decoding finishes).

A phone photo stored on its side is checked against Perplexity's answer to an
upright copy, because gufo turns it upright and Perplexity doesn't.

The requests in `fixtures/cases/limits.jsonl` that run with a 256-token limit must
really be split: the test fails one that gufo answers in a single pass, since
it wouldn't test splitting.

## Where the expected answers came from

Perplexity's code, run on `pplx-decider-v1.3` with its own settings
(bf16). Two copies of the model files were used:

| Setups | Model copy |
|---|---|
| separate, isolated, picture | as published |
| locate, short | as published, except `tokenizer.json`: an older version, the one the locate adapter accepts |

The locate adapter checks `tokenizer.json` against the one it was trained with
and refuses the published file, so Perplexity's locate code only runs on the
older one. Every token count in
Perplexity's answers matches gufo's, so the two tokenizers split this test's
text the same way.

Flash's answers (`flash`) came from the same code and settings on
`pplx-decider-flash-v1.3` as downloaded, every setup, on 2026-12-06. Its locate
adapter accepts the published `tokenizer.json`.

## Changed confidence

Measured 2026-12-24 on each model's Q8_0-bf16out and int4 files, extension
`5c62ab3` on gufo 0.45.0 (the same answers, byte for byte, as `787f38d` on
gufo 0.40.0), every request, command line.
Every number is counted where gufo and Perplexity both give it: refusals are
skipped, and a locate span counts only when both found it. A score (the
weighted level) has its own tolerance, 0.02 for each step between levels.

On `pplx-decider-v1.3`, the sections The request, Structure, Locate questions,
Images and Limits pass with changed confidence:

| Kind of number | How many | Average gap | Largest gap | Over its tolerance |
|---|---|---|---|---|
| locate span score | 146 | 0.0062 | 0.089 | 16 |
| score (weighted level) | 30 | 0.0046 | 0.036 | 0 |
| yes/no probability | 140 | 0.0029 | 0.036 | 3 |
| score confidence | 30 | 0.0053 | 0.030 | 2 |
| choice confidence | 32 | 0.0037 | 0.025 | 1 |
| choice probability | 104 | 0.0016 | 0.017 | 0 |
| score probability | 114 | 0.0027 | 0.016 | 0 |

The
locate and short-request answers came from the older `tokenizer.json` (above),
so treat their gaps as approximate. Perplexity's code computes in bf16, which
may account for some of the gap; that has not been proven.

On `pplx-decider-flash-v1.3`, Yes/no questions, Choice questions, Locate
questions, Several questions in one request, Images and Limits pass with changed confidence:

| Kind of number | How many | Average gap | Largest gap | Over its tolerance |
|---|---|---|---|---|
| locate span score | 97 | 0.0080 | 0.074 | 11 |
| choice confidence | 32 | 0.0081 | 0.048 | 5 |
| yes/no probability | 140 | 0.0022 | 0.041 | 2 |
| score (weighted level) | 30 | 0.0076 | 0.037 | 0 |
| choice probability | 104 | 0.0038 | 0.036 | 4 |
| score confidence | 30 | 0.0075 | 0.035 | 2 |
| score probability | 114 | 0.0035 | 0.024 | 1 |

Whether Flash's full-precision BF16 file closes the gap has not been checked.

Answers the rules let change on the Q8_0-bf16out files, every one, on 2026-12-24. Each prints as
`pass, changed confidence`:

| Model | Request | What changed |
|---|---|---|
| 27B | picture from a website (WebP): web content | chose "LLM quants" over "nuts"; Perplexity has the two exactly tied (0.3933 each) |
| 27B | locate hawk timestamps | span "2026-10-25 08:15" (0.514) missing |
| Flash | only choice; east cache check (the same question) | chose "second" over "first"; Perplexity has the two exactly tied (0.4956 each) |
| Flash | locate cache places | span "West Cache, under the fern, south of the nest" (0.527) extra |
| Flash | locate model names | span "8B" (0.502) extra |

Only the Q8_0-bf16out file is held to these rules. Smaller files drift further.

## The int4 files

The int4 files are not held to these rules; `tests/run.py` on them, 2026-12-24:

- `pplx-decider-v1.3-int4`: 3 checks pass, 9 pass with changed confidence,
  and Locate questions fails. Spans go missing or appear, clear ones included:
  "2026-10-16 07:22" (Perplexity 0.94) is missing from the hawk timestamps.
- `pplx-decider-flash-v1.3-int4`: 4 pass, 6 pass with changed confidence, and
  3 fail. Yes/no questions: in "crow signal" the choice question picks
  "winter" (0.90), where Perplexity picks "hawk" (0.51). Locate questions: spans
  go missing or appear, such as "Top Crown" (0.98) in "locate raided by".
  Limits: yes/no numbers on long split requests move by up to 0.098.

On `pplx-decider-v1.3-int4`:

| Kind of number | How many | Average gap | Largest gap | Over its tolerance |
|---|---|---|---|---|
| locate span score | 134 | 0.0577 | 0.389 | 56 |
| score confidence | 30 | 0.0394 | 0.227 | 16 |
| score (weighted level) | 30 | 0.0540 | 0.226 | 13 |
| score probability | 114 | 0.0227 | 0.214 | 39 |
| choice probability | 104 | 0.0144 | 0.121 | 25 |
| choice confidence | 32 | 0.0266 | 0.117 | 12 |
| yes/no probability | 140 | 0.0194 | 0.113 | 40 |

On `pplx-decider-flash-v1.3-int4`:

| Kind of number | How many | Average gap | Largest gap | Over its tolerance |
|---|---|---|---|---|
| choice confidence | 32 | 0.0861 | 0.513 | 16 |
| choice probability | 104 | 0.0418 | 0.473 | 36 |
| locate span score | 75 | 0.0520 | 0.387 | 27 |
| score (weighted level) | 30 | 0.0581 | 0.171 | 14 |
| score confidence | 30 | 0.0489 | 0.171 | 20 |
| score probability | 114 | 0.0250 | 0.166 | 48 |
| yes/no probability | 140 | 0.0132 | 0.157 | 28 |
