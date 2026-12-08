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
| `run.py` | the test |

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

The first check is that gufo was built from a commit of this extension with
no uncommitted changes, as `gufo diagnose --section extensions` reports it.
If not, the test prints `FAIL` with the reason and stops with exit 2, so a
result always names the code it tested.

Each guide section prints `pass`, `diverges` or `FAIL` and its feature claim on every
run, with what differed underneath. `diverges` means every answer and refusal
is Perplexity's, but some numbers fall outside the 0.02 tolerance from
Perplexity's setup; it prints how many and the largest gap. The test exits 1 only for a
`FAIL`. Three more checks print the same way: the server
gives the same answers as the command line, the server still answers after a
refusal, and the README's examples still get their answers. A section that no
case checked is a `FAIL` too, so a cut-down case file can't pass. With
`--only SETUP`, the sections outside that setup print `not run` instead. If a
model file or picture is missing, the test prints `skipped` and exits with 77;
that is not a pass. The first lines of the output name the gufo binary (by its
sha256) and the model file that were tested.

## What counts as the same answer

| Part of the answer | Rule |
|---|---|
| question names, order, types | exactly the same |
| `usage`: token counts and the number of passes (`sequences`) | exactly the same |
| probabilities, confidence, span scores | within 0.02 |
| the chosen option | gufo's own most likely option; the same as Perplexity's, unless Perplexity's top two are within 0.04, when either of those two passes |
| the score | within 0.02 for each step between levels |
| locate spans | the same, except a span scored within 0.05 of the 0.5 cut-off may be missing or extra |
| refusals | exit status 2 or HTTP 400, with the same reason; where Perplexity says "raise max_length", gufo says "raise --context" |

Some requests have no Perplexity refusal to copy, so gufo gives its own
reason, marked `"ours": true` in the case file:

- a few broken requests crash Perplexity's code instead of being refused;
- a locate question sent to a gufo started without `--decider-locate`
  (Perplexity's code always loads the locate adapter);
- a picture in GIF, BMP or TIFF, which Perplexity reads and gufo refuses.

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

## Measured divergence

On `pplx-decider-v1.3`, the sections The request, Structure, Locate questions,
Images and Limits diverge. gufo gives the same answers and refusals as
Perplexity, and splits requests the same way, but some numbers land further
than 0.02 from Perplexity's. Measured 2026-12-04 on the
Q8_0-bf16out file, every request, command line:

| Kind of number | How many | Average gap | Largest gap | Over 0.02 |
|---|---|---|---|---|
| locate span score | 142 | 0.0064 | 0.090 | 16 |
| yes/no probability | 125 | 0.0030 | 0.041 | 2 |
| score confidence | 22 | 0.0068 | 0.026 | 1 |
| score level probability | 87 | 0.0028 | 0.015 | 0 |
| choice probability | 60 | 0.0017 | 0.010 | 0 |
| choice confidence | 19 | 0.0037 | 0.015 | 0 |
| any number, in a request with a picture (2026-12-06) | 102 | 0.0044 | 0.030 | 4 |

One locate span, scored 0.51 by both, is missing from gufo's answer and another
is extra; the rules allow that. The full-precision BF16 file gave the same
gaps in an earlier run, so they don't come from the smaller file; for the
picture requests it was checked again on 2026-12-06, with the same result. Perplexity's
code computes in bf16, which may account for some of the gap; that has not
been proven.

On `pplx-decider-flash-v1.3`, The request, Yes/no questions, Choice questions,
Locate questions, Several questions in one request and Images diverge. Answers, refusals and splits match; numbers drift a little further
than on the 27B. Measured 2026-12-07 on the Flash Q8_0-bf16out file, every
request, command line:

| Kind of number | How many | Average gap | Largest gap | Over 0.02 |
|---|---|---|---|---|
| locate span score | 89 | 0.0087 | 0.072 | 12 |
| yes/no probability | 133 | 0.0028 | 0.040 | 2 |
| score confidence | 26 | 0.0079 | 0.032 | 4 |
| score level probability | 99 | 0.0039 | 0.022 | 2 |
| choice probability | 81 | 0.0044 | 0.032 | 8 |
| choice confidence | 25 | 0.0084 | 0.041 | 5 |
| any number, in a request with a picture | 102 | 0.0053 | 0.041 | 9 |

Two locate spans, scored 0.53 and 0.50, are extra in gufo's answer; the rules
allow that. Whether Flash's full-precision BF16 file closes the gap has not
been checked.

Only the Q8_0-bf16out file is held to these rules. Smaller files drift further.
