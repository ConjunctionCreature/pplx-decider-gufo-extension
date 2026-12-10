# pplx-decider gufo extension

Runs Perplexity's decision models,
[pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) (27B)
and the smaller
[pplx-decider-flash-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3),
on [gufo](https://github.com/gufo-org/gufo). It answers
yes/no (`noul`), `choice`, `score` and `locate` questions about a text, with or without
pictures, through `gufo decide` and `gufo serve decision`.

Only version 1.3 of the two models is supported.

Perplexity explains what the models do and how they were trained in
[Perplexity Decider](https://www.perplexity.ai/hub/blog/perplexity-decider).

- **Maintainer:** TMcManus (Conjunction Creature)
- **gufo version:** 0.40.0 or newer, extension API 0.3.67
- **Tested on:** Linux only, on an AMD Strix Halo iGPU (gfx1151)

## How it compares

Should you download a 27B model for this, or will a small one do? We ran
the same test items through five models, all served by gufo on one AMD Strix
Halo iGPU. Each model got one standard prompt per task.

Each cell gives the task's standard score, out of 100 (higher is better), and
the median seconds per item, sent one request at a time. "Measure" names the
score, as data-set leaderboards such as MTEB report it. d1-Omni-2B runs
through the [LFM3 extension](https://github.com/gufo-org/lfm3-gufo-extension);
Qwen3-Reranker-0.6B and EmbeddingGemma 2 are built into
[gufo](https://github.com/gufo-org/gufo).

| Task | Items | Measure | pplx-decider-v1.3 | pplx-decider-flash-v1.3 | d1-Omni-2B | Qwen3-Reranker-0.6B | EmbeddingGemma 2 |
|---|---|---|---|---|---|---|---|
| Reorder search results: science | 100 queries | nDCG@10 | 73 · 18.5 s | 69 · 3.2 s | 61 · 1.1 s | 70 · 0.25 s | 74 · 0.15 s |
| Reorder search results: finance | 100 queries | nDCG@10 | 43 · 13.6 s | 41 · 2.4 s | 35 · 0.79 s | 36 · 0.17 s | 36 · 0.12 s |
| Sort text into categories | 504 texts | macro-F1 | 89 · 2.6 s | 87 · 0.45 s | 79 · 0.15 s | 64 · 0.08 s | 84 · 0.01 s |
| Same meaning or not | 500 pairs | average precision | 97 · 0.89 s | 95 · 0.16 s | 93 · 0.04 s | 70 · 0.04 s | 60 · 0.01 s |
| How similar in meaning | 500 pairs | Spearman correlation | 95 · 0.90 s | 94 · 0.16 s | 90 · 0.04 s | 82 · 0.03 s | 89 · 0.01 s |
| Does the evidence support a claim | 250 claims | average precision | 96 · 0.84 s | 95 · 0.14 s | 92 · 0.05 s | 66 · 0.03 s | 51 · 0.02 s |
| Memory while serving (GiB) | | | 28.5 GiB | 6.2 GiB | 2.4 GiB | 2.0 GiB | 1.1 GiB |
| Load time | | | 7.1 s | 2.1 s | 0.8 s | 0.7 s | 1.9 s |

pplx-decider-v1.3 had the best score on five of the six tasks. It was 15 to
260 times slower than the three small models and needed more than ten times their memory.
pplx-decider-flash-v1.3 scored within 4 points of it on every task, in about a sixth
of the time and a fifth of the memory.
On the science search task, EmbeddingGemma 2 scored as well in under a hundredth
of the time. A search item is one query with 20 documents. How we measured it,
the prompts, the sample sizes and how far each score could move with a
different sample are in [docs/comparison.md](docs/comparison.md). Only the totals were kept, not
each item's answer, so the scores can be checked only by running the comparison again.

## Quick start

With this extension installed (see "Install" below), download the model
and start the server:

```sh
gufo model install pplx-decider-v1.3
m=~/.local/share/gufo/models/pplx-decider-v1.3
gufo serve decision --model pplx-decider-v1.3 --decider-mode isolated \
  --mmproj $m/mmproj-pplx-decider-v1.3-BF16.gguf \
  --decider-locate $m/locate-span/locate_config.json
```

The install also fetches the vision file and the `locate-span` folder, and
prints where it put them. gufo doesn't pass them on by itself, so the serve
command names them: they turn on pictures and `locate` questions. If you set
`GUFO_MODELS_DIR` or `XDG_DATA_HOME`, use the paths the install printed.
`--decider-mode isolated` reads the
text once for all the questions in a request, so many questions cost about
as much as one. Perplexity's default is `separate`; see "Starting gufo".

Then, in another terminal, ask it a question:

```sh
curl http://127.0.0.1:8080/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": "My integration keeps failing with a 401 since we rotated our API key. Please help.",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": {
          "billing": "Charges and refunds",
          "support": "Technical integration errors",
          "sales": "Questions about buying a product"
        }
      },
      "urgent": {
        "type": "noul",
        "instructions": "Is the customer unable to work until this is fixed?"
      }
    }
  }'
```

gufo answers with one line of JSON:

```json answer
{"answers":{"team":{"type":"choice","probabilities":{"billing":0.00024665705365768946,"support":0.9994009533085669,"sales":0.0003523896377753679},"choice":"support","confidence":0.9991014299628502},"urgent":{"type":"noul","noul":0.8218424075292824}},"usage":{"input_tokens":134,"output_tokens":0,"sequences":1},"model":"pplx-decider-v1.3"}
```

For Flash, put `pplx-decider-flash-v1.3` wherever these commands say
`pplx-decider-v1.3`; everything else
is the same, and its answers name `pplx-decider-flash-v1.3`.
The numbers differ: Flash is a different model.

`gufo decide --model … --request request.json` answers the same JSON from a
file, with no server. `docs/how-to.md` shows every kind of question.

## Starting gufo

These are set once, when gufo starts, and apply to every request. With
files you downloaded yourself, name each one:

```sh
gufo serve decision --model pplx-decider-v1.3-Q8_0-bf16out.gguf \
  --mmproj mmproj-pplx-decider-v1.3-BF16.gguf --decider-locate locate-span \
  --decider-mode isolated --context 32768
```

`docs/how-to.md` says what each one does, under "Start gufo".
`--decider-locate` turns on `locate` questions. On the 27B with `--context
32768`, loading it added 3 seconds to startup and 1.3 GiB of memory, and left
every other answer unchanged.

`--decider-mode` is the one choice to make. Perplexity's default,
`separate`, reads the text again for each question, so adding a question
never changes another's answer. `isolated`, used in these examples, reads it
once: 16 questions take about as long as one or two, and an answer can move
a little with the other questions in the request. The guide's "Several
questions in one request" has the numbers.

## Fidelity

Every answer in the guide is checked against Perplexity's own code.
[docs/fidelity.md](docs/fidelity.md) says how close gufo comes, and where it
behaves differently on purpose.

## Weights

We converted each model from Perplexity's weights: 8-bit layers and a 16-bit
output layer. The files are on Hugging Face:
`ConjunctionCreature/pplx-decider-v1.3-GGUF` and
`ConjunctionCreature/pplx-decider-flash-v1.3-GGUF`. Pictures also need the
model's vision file, passed with `--mmproj`, and `locate` questions need the
`locate-span` folder from Perplexity's own repository for that model. Use the
vision file and folder made for the same model.

| Model | Model file | Vision file | GPU memory, `--context` 8192 | GPU memory, `--context` 32768 |
|---|---|---|---|---|
| pplx-decider-v1.3 | `pplx-decider-v1.3-Q8_0-bf16out.gguf`, 29.8 GB | `mmproj-pplx-decider-v1.3-BF16.gguf`, 0.93 GB | 29.6–30.9 GB | 34.6–36.0 GB |
| pplx-decider-flash-v1.3 | `pplx-decider-flash-v1.3-Q8_0-bf16out.gguf`, 5.8 GB | `mmproj-pplx-decider-flash-v1.3-BF16.gguf`, 0.68 GB | 6.0–6.8 GB | 9.4–10.3 GB |

GPU memory is the peak above idle in `gufo decide`, measured 2026-12-08: the
low end with text only, the high end with the vision file or the
`locate-span` folder loaded.

## Install

Needs gufo 0.40.0 or newer. From a checkout of this repo:

```sh
gufo extension install /absolute/path/to/this/repo
```

gufo builds the extension as a module in about 12 seconds and keeps it in its
extensions folder (`GUFO_EXTENSIONS_DIR`). After upgrading gufo, run
`gufo extension update` to rebuild it.

With Nix, `flake.nix` builds gufo 0.40.0 with this extension inside. From a
checkout, adding gufo's binary cache (without it, Nix compiles the ROCm
toolchain first, which takes hours):

```sh
nix build . --extra-experimental-features 'nix-command flakes' \
  --option extra-substituters https://gufo.cachix.org \
  --option extra-trusted-public-keys 'gufo.cachix.org-1:rfZe3n4lHINgyoACKzs5EthIZmBNvEyCCtufUpth0PE='
./result/bin/gufo diagnose --section extensions   # lists pplx_decider
```

Nix applies the two `--option` settings only for a trusted user; otherwise
put them in `nix.conf`. Built and answered a request on 2026-12-09 (Linux,
`gfx1151`; about 14 minutes with the cache the first time).

## Tests

The how-to guide, `docs/how-to.md`, is part of the test: `tests/run.py` sends every
request in it, and every case in `tests/fixtures/cases/`, to gufo and checks the answer
against Perplexity's. `tests/README.md` says how to run it.

## Test results

`tests/run.py` runs 13 checks on each model, with the extension installed as a
module in gufo 0.40.0 (2026-12-09, version 0.1.2). Each check compares gufo's answers with
Perplexity's code and ends in one of three results:

| Result | Meaning |
|---|---|
| pass | every answer and refusal is the same as Perplexity's, and every number is within 0.02 of Perplexity's |
| pass, changed confidence | every answer is the same, but some number is more than 0.02 off; or an answer differs only where Perplexity's own scores were a near tie: its top two choices within 0.04, or a locate span within 0.05 of the 0.5 cut-off. The test lists each change |
| fail | any other different answer or refusal |

| Model | Pass | Pass, changed confidence | Fail |
|---|---|---|---|
| pplx-decider-v1.3 | 8 | 5 | 0 |
| pplx-decider-flash-v1.3 | 7 | 6 | 0 |

How far gufo's numbers are from Perplexity's, over every number both give.
Most are probabilities and confidences from 0 to 1, allowed 0.02; a score's
weighted level is allowed 0.02 for each step between levels.

| Model | Numbers | Average gap | Largest gap | Over 0.02 | Answers changed at a near tie |
|---|---|---|---|---|---|
| pplx-decider-v1.3 | 596 | 0.004 | 0.090, a locate span; 0.036 for any other answer | 22 (4%) | 2 |
| pplx-decider-flash-v1.3 | 547 | 0.005 | 0.072, a locate span; 0.047 for any other answer | 26 (5%) | 4 |

Those six changed answers are each at a near tie;
`tests/README.md` lists them. Flash also matches Perplexity's code run on the
CPU on 148 of 149 requests. [docs/QUALITY.md](docs/QUALITY.md) has the details
and what is not covered.

## Benchmarks

On the Strix Halo, one yes/no question about 1,900 tokens of text takes
3.4 s on the 27B and 0.54 s on Flash; about 27,500 tokens take 59 s and 13 s.
Asking 8 questions in `isolated` mode costs little more than one.
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has every workload and how they
were measured.

## Known gaps

- `box` questions are not supported.
- Pictures go inside the request as base64 text (a data URL), in PNG, JPEG
  or WebP: `"images": ["data:image/jpeg;base64,/9j/4AAQ..."]`. A web address
  (`https://...`) or a file path is refused.
- `--context` stops at 32,768 tokens. Longer text is refused with the number
  of tokens it needs.
- A request can't be cancelled once it starts: gufo 0.40.0 gives decision
  extensions no way to stop. If the client hangs up, the request still runs
  to the end, and later requests wait for it.
- Sending several requests at once adds no speed: gufo answers them one
  after another.

## Credits

Code copied or adapted from other projects, each file at the revision named:

| Here | From |
|---|---|
| `src/half.hip` (16-bit multiply, cut down) | gufo [`src/families/qwen/kernels/prefill_fp16.hip`](https://github.com/gufo-org/gufo/blob/f81a286/src/families/qwen/kernels/prefill_fp16.hip) |
| `src/engine.hip` (two-way attention, adapted) | DiffusionGemma extension [`src/attention.hip`](https://github.com/gabrielperales/diffusiongemma-gufo-extension/blob/8941b24/src/attention.hip) |
| `src/vision/encoder.hip`, `encoder.hpp` (Flash's picture encoder) | gufo [`src/families/qwen/vision/encoder.hip`](https://github.com/gufo-org/gufo/blob/f81a286/src/families/qwen/vision/encoder.hip), [`encoder.hpp`](https://github.com/gufo-org/gufo/blob/f81a286/src/families/qwen/vision/encoder.hpp) |
| `src/vision/device_input.hip`, `device_input.hpp` | gufo [`src/families/qwen/vision/device_input.hip`](https://github.com/gufo-org/gufo/blob/f81a286/src/families/qwen/vision/device_input.hip), [`device_input.hpp`](https://github.com/gufo-org/gufo/blob/f81a286/src/families/qwen/vision/device_input.hpp) |
| `src/vision/hipblaslt_gemm.hip`, `gemm.hpp` | gufo [`src/families/qwen/kernels/hipblaslt_gemm.hip`](https://github.com/gufo-org/gufo/blob/f81a286/src/families/qwen/kernels/hipblaslt_gemm.hip), [`ops/gemm.hpp`](https://github.com/gufo-org/gufo/blob/f81a286/src/families/qwen/kernels/ops/gemm.hpp) |

Each copied file says what was changed, at its top or above the copied code.

Built with help from AI agents.

## License

The extension's code is under the MIT License (`LICENSE`). Code copied from
gufo and the DiffusionGemma extension keeps its own MIT license; `NOTICE` holds
both, and "Credits" lists the files.

The models are Perplexity's, under the Apache License 2.0. Our converted files
on Hugging Face carry that license and a `NOTICE` saying what we changed. The
`locate-span` folder is Perplexity's own, fetched from their repository.

## Release history

See `CHANGELOG.md`.
