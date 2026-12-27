# Fidelity

This extension aims to give the answers Perplexity's own code gives: the
`pplx_decider` Python package (0.5.0), run on each model's original
checkpoint. Every request in the how-to guide, and every case in
`tests/fixtures/cases/`, holds that code's answer on both models, and `tests/run.py`
checks gufo against it.

Where Perplexity's code behaves differently from TypeSafe's hosted Jev, this
extension follows Perplexity's code; "Perplexity's code and Jev" below lists
those places.

## What each test claims

`tests/run.py` prints one line per guide section, with its feature claim:

| Cases | Feature claim |
|---|---|
| `tests/fixtures/cases/request.jsonl` | any text, and a state of any JSON type, gets Perplexity's answers. |
| `tests/fixtures/cases/noul.jsonl` | each yes/no answer matches Perplexity's. |
| `tests/fixtures/cases/choice.jsonl` | each choice matches Perplexity's: the same option wins, unless Perplexity's top two are within 0.04. |
| `tests/fixtures/cases/score.jsonl` | each score matches Perplexity's, level by level. |
| `tests/fixtures/cases/locate.jsonl` | the spans are Perplexity's; a span may be missing or extra only if its score is within 0.05 of 0.5. |
| `tests/fixtures/cases/structure.jsonl` | structured instructions, options and levels, and every way of leaving the wording out, get Perplexity's answers. |
| `tests/fixtures/cases/several-questions.jsonl` | in both modes, every answer matches Perplexity's in the same mode. |
| `tests/fixtures/cases/images.jsonl` | PNG, JPEG and WebP pictures get Perplexity's answers, a tagged phone photo gets the answer for the upright photo, and GIF, BMP and TIFF are refused. |
| `tests/fixtures/cases/limits.jsonl` | split requests get Perplexity's answers in more than one pass, and text that cannot fit is refused with the number of tokens it needs. |
| `tests/fixtures/cases/refused.jsonl` | every request Perplexity refuses is refused with the same reason, word for word, and requests that crash Perplexity's code are refused with a clear one. |

"Matches" allows a tolerance: each probability, confidence and span score may
be up to 0.02 from Perplexity's. A section prints `pass, changed confidence` when its only
differences are ones the rules allow: numbers outside that tolerance, or an
answer that changed at a near tie (Perplexity's top two choices within
0.04 of each other, or a locate span within 0.05 of the 0.5 cut-off). Any
other different answer or refusal prints `FAIL`.

The exact rules for "the same answer", and how far gufo's numbers are from
Perplexity's today on each model, are in `tests/README.md` ("What counts as
the same answer" and "Changed confidence").

## Several questions in one request

In `isolated` mode, answers can move with the other questions asked.
Perplexity's code in isolated mode moves the same answers by the same
amounts, so the test compares each mode with Perplexity's code in that mode.

## Phone photos

gufo turns a photo stored on its side upright before reading it (EXIF
orientation). Perplexity's code reads it as stored, on its side. So the
answer shown here, and the one the test checks, is Perplexity's answer to an
upright copy of the photo:

```json request
{
  "state": "from Pip's phone, 16:05",
  "questions": {
    "sky_at_top": {"type": "noul", "instructions": "Is the sky at the top of the picture?"},
    "heads_above_feet": {
      "type": "noul",
      "instructions": "Are the squirrels' heads above their feet?"
    },
    "branch_edge": {
      "type": "choice",
      "instructions": "Which edge of the picture is the branch along?",
      "criteria": {"top": null, "bottom": null, "left": null, "right": null}
    }
  },
  "images": ["<tests/fixtures/pictures/selfie-sideways.jpg as a data: link>"]
}
```

```json answer
{
  "answers": {
    "sky_at_top": {"type": "noul", "noul": 0.989},
    "heads_above_feet": {"type": "noul", "noul": 0.995},
    "branch_edge": {
      "type": "choice",
      "probabilities": {"top": 0.002, "bottom": 0.994, "left": 0.003, "right": 0.002},
      "choice": "bottom",
      "confidence": 0.992
    }
  },
  "usage": {"input_tokens": 4942, "output_tokens": 0, "sequences": 3}
}
```

Shown from `tests/fixtures/cases/images.jsonl`.

## Different from Perplexity

| What | Perplexity | gufo |
|---|---|---|
| GIF, BMP and TIFF pictures | reads them | gufo refuses them before the extension sees them: `image data URL type "image/gif" is not supported; use PNG, JPEG or WebP` |
| Phone photos stored on their side | reads them on their side | turns them upright first |
| Picture as a file path or a Python image | accepted | refused, and so is a web address: only base64 data URLs (`data:image/jpeg;base64,...`) |
| Numbers | the reference | mostly within 0.02 of it; locate span scores up to 0.09 away. The int4 files drift further ([Test results](../README.md#test-results)) |
| Requests that crash Perplexity's code | a Python error | refused with a reason |
| Locate without its adapter | loads it on first use | refused: start gufo with `--decider-locate DIR` |
| Length limit | can be raised past 32,768 | `--context` stops at 32,768 |
| Questions per request | 128 for `locate`, no limit for other types | at most 128 for every request |
| Images per request | no fixed limit | at most 16, and decoding stops early once `--context` cannot fit |
| Temperature, raw scores (`logits`), the packed "fast path" (`fast.py`, CUDA only) | supported | not supported |

## Perplexity's code and Jev

The request shape is TypeSafe's System One API, which Jev serves. Perplexity's
code differs from Jev in these places, and this extension follows
Perplexity's code:

| What | Jev | Perplexity's code, and gufo |
|---|---|---|
| `model` | required; the answer names the version that replied | Perplexity's code doesn't read it; `gufo serve` refuses a name it doesn't serve, `gufo decide` ignores it |
| A picture in `assets`, named in `state` | read | ignored, with no error: the answer is given without the picture |
| Score levels | 1 to 10 | 2 to 255 |
| A bad request | HTTP 422 with a `detail` list | HTTP 400 with the reason in `error.message` |

### Coming from Jev

A request written for Jev mostly works as it is. Where it doesn't:

| A Jev request | Here |
|---|---|
| `"model": "jev-latest"` | `gufo serve` answers 404 `unknown decision model`. Send the name `/v1/models` lists, or leave `model` out. `gufo decide` ignores it. |
| A picture in `assets`, named in `state` | Ignored: the answer is given without the picture, with no error. Put pictures in `images`. |
| `box` questions | Refused: `type must be 'choice', 'noul' or 'score'` |
| A score with one level | Refused: `a score needs at least two ordered levels` |
| A gzip body, a multipart upload, or a byte-order mark | `gufo serve` answers 400 `invalid_json`. Send plain JSON. |
| `Authorization` and `TypeSafe-Danger-Zone-*` headers | Ignored |
| Structure (objects and lists) in `state`, `instructions`, options, `true`/`false` and levels | Works, the same as Perplexity |
