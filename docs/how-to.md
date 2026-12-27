# How to use the pplx-decider extension

This guide shows every feature with a real request and the answer
pplx-decider-v1.3 gives, rounded to 3 decimals.

Every example here is also a test: `tests/run.py` sends each request to gufo
and checks the answer. Each section ends with the file of extra cases it is
tested with. What the tests check the answers against, and how close they
must be, is in [fidelity.md](fidelity.md).

## Start gufo

Install this extension (see the README) and start the decision server:

```sh
gufo serve decision --model pplx-decider-v1.3-Q8_0-bf16out.gguf
```

Send a request to the server as JSON:

```sh
curl -s http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d @request.json
```

Or answer it from the command line, with no server:

```sh
gufo decide --model pplx-decider-v1.3-Q8_0-bf16out.gguf --request request.json
```

`gufo decide --jsonl` reads one request per line and writes one answer per
line, in the same order. Both ways give the same answers; the test checks that.

Options for both commands:

| Option | What it does |
|---|---|
| `--mmproj FILE` | the vision file; needed for pictures |
| `--decider-mode isolated` | **recommended:** reads the text once for all questions, so many questions cost about as much as one or two; a 1-question request still runs the exact same pass as `separate` (code default: `separate`, one full pass per question); see "Several questions in one request" |
| `--decider-locate DIR` | the `locate-span` folder from the model's checkpoint, or its `locate_config.json` (the path `gufo model install` prints); needed for `locate` questions |
| `--context N` | the most tokens one pass may use; 32,768 at most; gufo's default is 8,192 |

## The request

The request and answer follow the shape of TypeSafe's System One API. A
request has a `state` (the text to ask about), `questions`, and optionally
`images`. Each question has a name, a `type`, and optionally `instructions`
and `criteria`. Each answer has the question's name, in the order the
questions were sent, and `usage` counts the tokens read (`input_tokens`) and
the passes made (`sequences`). `output_tokens` is always 0: the model picks
answers, it writes no text.

The `state` may be any text: other languages, emoji, words that look like the
model's own control words. A `state` that is an object, a list or a number is
turned into JSON text first; see "Structure" below.

```json request
{
  "state": "Nest 🌰🌰 👩‍👩‍👧 under the oak 🦅?",
  "questions": {"hawk": {"type": "noul", "instructions": "Is a hawk mentioned?"}}
}
```

```json answer
{
  "answers": {"hawk": {"type": "noul", "noul": 0.625}},
  "usage": {"input_tokens": 95, "output_tokens": 0, "sequences": 1}
}
```

```json request
{
  "state": {"cache": 7, "nuts": ["acorn", "é", null, true, 1.5]},
  "questions": {"hawk": {"type": "noul", "instructions": "Is a hawk mentioned?"}}
}
```

```json answer
{
  "answers": {"hawk": {"type": "noul", "noul": 0.003}},
  "usage": {"input_tokens": 93, "output_tokens": 0, "sequences": 1}
}
```

Tested by `tests/fixtures/cases/request.jsonl`.

## Yes/no questions (`noul`)

A `noul` question asks something that is true or false. The answer `noul` is
the probability that it is true, from 0 to 1. `criteria` may describe what
true and false mean: `{"true": "...", "false": "..."}`.

```json request
{
  "state": "Dear Tan,\n\nSaw a hawk over the meadow this morning, high and fast. Nessa touched the east cache at 06:48 and left, no stealing, just casing. Bramble hit the high shelf at 06:10. Cold by midnight. Watch for her again.\n\nI am Pip. Stay warm.",
  "questions": {
    "hawk_warning": {"type": "noul", "instructions": "Is Pip reporting a real hawk sighting?"},
    "priority": {
      "type": "choice",
      "instructions": "What is Pip chiefly warning about?",
      "criteria": {
        "hawk": "a hawk over the meadow",
        "nessa": "Nessa casing the east cache",
        "bramble": "Bramble hitting the high shelf",
        "winter": "cold by midnight"
      }
    }
  }
}
```

```json answer
{
  "answers": {
    "hawk_warning": {"type": "noul", "noul": 0.725},
    "priority": {
      "type": "choice",
      "probabilities": {"hawk": 0.01, "nessa": 0.937, "bramble": 0.042, "winter": 0.011},
      "choice": "nessa",
      "confidence": 0.916
    }
  },
  "usage": {"input_tokens": 312, "output_tokens": 0, "sequences": 2}
}
```

Tested by `tests/fixtures/cases/noul.jsonl`.

## Choice questions (`choice`)

A `choice` question picks one option. `criteria` maps each option name to a
short description, or to `null`. The answer gives the winning `choice`, each
option's probability, and the `confidence`.

```json request
{
  "state": "Watch list, 2026-10-24. Damp evening. Top threats: hawk over meadow (needs camera 2); Nessa at east cache; Bramble at high shelf, confirmed 06:10; Hazel at meadow edge. Checks: High Shelf, East Cache, Meadow Corner. Nut totals 40 short.",
  "questions": {
    "top_threat": {
      "type": "choice",
      "instructions": "Which threat should Tan worry about first?",
      "criteria": {
        "hawk": "hawk over the meadow, needs confirmation",
        "nessa": "Nessa at the east cache",
        "bramble": "Bramble at the high shelf",
        "hazel": "Hazel the weasel at the meadow edge"
      }
    },
    "hawk_urgency": {
      "type": "score",
      "instructions": "How urgent is the hawk threat?",
      "criteria": ["low", "moderate", "high", "critical"]
    }
  }
}
```

```json answer
{
  "answers": {
    "top_threat": {
      "type": "choice",
      "probabilities": {"hawk": 0.019, "nessa": 0.031, "bramble": 0.94, "hazel": 0.011},
      "choice": "bramble",
      "confidence": 0.92
    },
    "hawk_urgency": {
      "type": "score",
      "probabilities": {"0": 0.023, "1": 0.18, "2": 0.713, "3": 0.084},
      "legend": {"0": "low", "1": "moderate", "2": "high", "3": "critical"},
      "score": 1.857,
      "confidence": 0.689
    }
  },
  "usage": {"input_tokens": 333, "output_tokens": 0, "sequences": 2}
}
```

Tested by `tests/fixtures/cases/choice.jsonl`.

## Score questions (`score`)

A `score` question places the text on a scale. `criteria` lists 2 to 255
levels, lowest first. The answer `score` is the expected level: 0 is the first
level, and 1.6 means between the second and third, nearer the third. Each
level's probability is given too, with the level names as `legend`.

```json request
{
  "state": "LEDGER, October 2026. East Cache: 42 hazelnuts buried 2026-09-12; Nessa touched it 06:48 but did not steal, ~30 left. West Cache: 67 acorn-half nuts, ~62 left. High Shelf: 18 walnuts, raided by Bramble, ~4 left. Snow coming; recheck East Cache.",
  "questions": {
    "urgency": {
      "type": "score",
      "instructions": "How urgent is the East Cache check given snow is coming?",
      "criteria": ["low", "moderate", "urgent", "critical"]
    }
  }
}
```

```json answer
{
  "answers": {
    "urgency": {
      "type": "score",
      "probabilities": {"0": 0.01, "1": 0.202, "2": 0.759, "3": 0.029},
      "legend": {"0": "low", "1": "moderate", "2": "urgent", "3": "critical"},
      "score": 1.808,
      "confidence": 0.75
    }
  },
  "usage": {"input_tokens": 172, "output_tokens": 0, "sequences": 1}
}
```

Tested by `tests/fixtures/cases/score.jsonl`.

## Locate questions (`locate`)

A `locate` question finds pieces of the text (spans). The question name is
what to look for; `instructions` can describe it more precisely. Each span has its
`start` and `end` position in the state (in characters, `end` not included),
its `text`, and a `score`. Spans scoring under 0.5 are left out.

Locate needs `--decider-locate DIR`. It works only on a non-empty text state,
with no images and at most 128 questions. Locate questions can sit beside
other questions in one request.

```json request
{
  "state": "Dear Tan,\n\nSaw a hawk over the meadow at 07:15. Nessa at the east cache at 06:48; she touched it and left. Bramble tried the high shelf at 06:10. Hazel at the meadow edge. Cold by midnight.\n\nI am Pip. Stay warm.",
  "questions": {
    "names": {"type": "locate", "instructions": "all animal names mentioned"},
    "times": {"type": "locate", "instructions": "all timestamps mentioned"}
  }
}
```

```json answer
{
  "answers": {
    "names": {
      "type": "locate",
      "spans": [{"start": 17, "end": 21, "text": "hawk", "score": 0.998}]
    },
    "times": {
      "type": "locate",
      "spans": [
        {"start": 41, "end": 46, "text": "07:15", "score": 0.998},
        {"start": 75, "end": 80, "text": "06:48", "score": 0.982},
        {"start": 139, "end": 144, "text": "06:10", "score": 0.988},
        {"start": 180, "end": 188, "text": "midnight", "score": 0.845}
      ]
    }
  },
  "usage": {"input_tokens": 145, "output_tokens": 0, "sequences": 1}
}
```

```json request
{
  "state": "Cache 14 under the beech root: 9 acorns, dug up?",
  "questions": {"k": {"type": "locate", "instructions": "Hawk sightings"}},
  "images": ["<tests/fixtures/pictures/icon.png as a data: link>"]
}
```

```text refusal
Locate requires text state, no images, and at most 128 questions
```

Tested by `tests/fixtures/cases/locate.jsonl`.

## Structure

`instructions`, each choice's description, the `true` and `false`
descriptions and each score level may be text, or any JSON: an object, a
list, a number. So may the `state`. JSON is turned into text before the model
reads it, so the model sees the keys and their nesting. Use it when your data
is already structured, such as an email's fields, a category tree, or options
described by what they cover and what they don't.

```json request
{
  "state": "Ticket 4411 from Dana Ortiz <dana@acorn-supply.example>: our March invoice charged us twice for the walnut order. Please refund one of the charges this week; we are closing our books Friday.",
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": {
        "billing": {
          "handles": ["charges", "refunds", "invoices"],
          "not": "product questions"
        },
        "support": {"handles": ["errors", "outages"]},
        "sales": {"handles": ["quotes", "new orders"]}
      }
    }
  }
}
```

```json answer
{
  "answers": {
    "team": {
      "type": "choice",
      "probabilities": {"billing": 0.999, "support": 0.001, "sales": 0.0},
      "choice": "billing",
      "confidence": 0.998
    }
  },
  "usage": {"input_tokens": 157, "output_tokens": 0, "sequences": 1}
}
```

Tested by `tests/fixtures/cases/structure.jsonl`.

## Several questions in one request

A request can ask up to 128 questions about the same state. The answers
come back in the order the questions were sent.

There are two ways to answer them, set with `--decider-mode` when gufo starts
for every request it serves. The two names are Perplexity's own, and they
sound like synonyms in plain English because they name different parts of how
the model runs:

- `isolated` runs **one shared pass** for the whole request, using an
  isolated-questions attention mask so questions cannot look directly at each
  other. The state still looks at every question, so answers can move a little
  with the other questions in the request.
- `separate` (the code default, kept to match Perplexity's Python SDK) runs a
  **separate pass** for each question, reading the whole state over again
  every time. Adding a question never changes another's answer.

Nothing is cached between questions or between requests: in `separate` mode
the model reads the whole state again for every question, and a second
request about the same state is read from the start.

| Mode | What the name means | Speed | Answers |
|---|---|---|---|
| `isolated` (`--decider-mode isolated`, **recommended**) | one shared pass; questions don't look directly at each other, but the state sees all of them | 16 questions take about as long as one or two | answers can move with the other questions; a 1-question request is identical to `separate` |
| `separate` (code default) | one separate pass per question; re-reads the state every time | 16 questions take 16 times as long as one | adding a question never changes another's answer |

### Why to always start the server in isolated mode

Start the server with `--decider-mode isolated`. A single-question request on
an `isolated` server runs the exact same pass as `separate`, so you never lose
access to `separate` answers — if you ever want a question answered with no
other questions in view, just send it in its own request.

In `isolated` mode, extra questions are almost free. That turns "one question
per document" into "a whole checklist per document":

| 16 questions about one text | `separate` | `isolated` |
|---|---|---|
| a 240-word science abstract | 13 s | 1.6 s |
| a 1,700-word text | 80 s | 6 s |

Measured with pplx-decider-v1.3 (27B, Q8_0), the median over 40 abstracts
and 10 long texts.

So jobs like these become practical:

- sorting each incoming email by a dozen questions at once (urgent? from a
  person? needs a reply? which project?), where an occasional different call
  is fine;
- checking a long log, transcript or report against a whole checklist;
- tagging every document in a pile with several labels in one pass.

The price is that each answer is made with the other questions in view, so
answers can move. On the same tests:

- With 16 questions, 18 of 640 choice and score answers differed from
  `separate` on the abstracts (about 1 in 35), and 16 of 160 on the long texts
  (1 in 10).
- Different is not the same as wrong. On 300 science claims with known
  answers, asking 15 other questions alongside each one changed 9 answers: 6
  became wrong and 3 became right, so the score went from 265 right to 262.
  With each claim's abstract hidden among 7 others (about 1,700 words), 12
  answers changed: 5 became wrong and 7 became right, 260 right to 262 with
  15 other questions.

Always start the server in `isolated` mode for normal use — especially with
`pplx-decider-flash-v1.3`. If a call has low confidence or high stakes,
switching to `separate` is rarely what saves you: ask `pplx-decider-v1.3` (or
another model) for a second opinion, or re-send that one question on its own
to check it without peer questions. Start in `separate` mode only for the rare
cases where a multi-question client needs zero drift — apples-to-apples
benchmarks against other models or Perplexity's published numbers, or a score
tracked over months while the question list changes.

This request is
answered in `separate` mode:

```json request
{
  "state": "Quick notes, 2026-10-26. Q5_K_S: best balance for counting, 30W. Gemma-3-2b: best at idle power, worse at counts. llama-3.1-8B-q4_k_s: best at counts, higher power. Q6_K: smooth but weak at counts. Do not run any model in hibernation; solar is weak.",
  "questions": {
    "best_for_counts": {
      "type": "choice",
      "instructions": "Which model should Tan use for cache counting?",
      "criteria": {
        "q5_k_s": "Q5_K_S, the best balance",
        "llama_3_1": "llama-3.1-8B-q4_k_s, best at counting but higher power",
        "gemma_3_2b": "Gemma-3-2b on low power",
        "q6_k": "Q6_K, smooth but weak at counts"
      }
    },
    "safe_to_run": {
      "type": "noul",
      "instructions": "Should Tan run any model during hibernation?"
    },
    "recommendation": {
      "type": "score",
      "instructions": "How trustworthy are Tan's notes on Q5_K_S?",
      "criteria": ["low", "moderate", "high", "certain"]
    }
  }
}
```

```json answer
{
  "answers": {
    "best_for_counts": {
      "type": "choice",
      "probabilities": {"q5_k_s": 0.8, "llama_3_1": 0.192, "gemma_3_2b": 0.005, "q6_k": 0.002},
      "choice": "q5_k_s",
      "confidence": 0.734
    },
    "safe_to_run": {"type": "noul", "noul": 0.001},
    "recommendation": {
      "type": "score",
      "probabilities": {"0": 0.058, "1": 0.466, "2": 0.421, "3": 0.055},
      "legend": {"0": "low", "1": "moderate", "2": "high", "3": "certain"},
      "score": 1.473,
      "confidence": 0.411
    }
  },
  "usage": {"input_tokens": 566, "output_tokens": 0, "sequences": 3}
}
```

Tested by `tests/fixtures/cases/several-questions.jsonl`.

## Images

Pictures go inside the request as base64 text (a data URL), in PNG, JPEG
or WebP: `"images": ["data:image/jpeg;base64,/9j/4AAQ..."]`. A web address
(`https://...`) or a file path is refused, and so is any other format. They
need `--mmproj FILE`.

Pictures belong to the whole request, like the state: every question is
asked about the state and all the pictures together (up to 16 per request).
To ask about one picture alone, send it in its own request.

Pictures bigger than 1,638,400 pixels (1.6 MP) are shrunk to that size,
keeping their shape. A 1.6 MP picture uses about 1,600 tokens of the limit.
A photo stored on its side with a rotation tag (EXIF orientation) is turned
upright first.

```json request
{
  "state": "camera 2, 07:42",
  "questions": {
    "q_hawk": {
      "type": "noul",
      "instructions": "Is a hawk clearly overhead in this picture?"
    },
    "q_branches": {"type": "noul", "instructions": "Are branches visible framing the sky?"},
    "q_overcast": {
      "type": "score",
      "instructions": "How overcast is the sky?",
      "criteria": ["clear", "partly", "mostly", "overcast"]
    }
  },
  "images": ["<tests/fixtures/pictures/camera-hawk_overhead.jpg as a data: link>"]
}
```

```json answer
{
  "answers": {
    "q_hawk": {"type": "noul", "noul": 0.973},
    "q_branches": {"type": "noul", "noul": 0.99},
    "q_overcast": {
      "type": "score",
      "probabilities": {"0": 0.065, "1": 0.093, "2": 0.316, "3": 0.526},
      "legend": {"0": "clear", "1": "partly", "2": "mostly", "3": "overcast"},
      "score": 2.303,
      "confidence": 0.303
    }
  },
  "usage": {"input_tokens": 1783, "output_tokens": 0, "sequences": 3}
}
```

A picture in another format is refused:

```json request
{
  "state": "Tan's plan of the tree hole",
  "questions": {
    "rooms": {
      "type": "choice",
      "instructions": "Which of these rooms or spots are visible in the drawing?",
      "criteria": {
        "nut store": "the nut store",
        "sleeping nest": "the sleeping nest",
        "escape tunnel": "the escape tunnel",
        "attic": "an attic"
      }
    }
  },
  "images": ["<tests/fixtures/pictures/paint_plan.bmp as a data: link>"]
}
```

```text refusal
image data URL type "image/bmp" is not supported; use PNG, JPEG or WebP
```

Tested by `tests/fixtures/cases/images.jsonl`.

## Limits

- **Questions:** 1 to 128 per request.
- **Images:** up to 16 per request; decoding stops early if the images and
  state already exceed `--context`.
- **Options:** 1 to 255 per `choice` question, 2 to 255 levels per `score`
  question.
- **Length:** one pass holds at most `--context` tokens (32,768 at most).
  Text is never cut. When the state and all questions don't fit in one pass,
  the questions are split over several passes, each with the whole state.
  This needs `--decider-mode isolated` or locate questions; `separate` already
  uses one pass per question. If the state and a single question don't fit,
  the request is refused.

This request was answered with `--context 256 --decider-mode isolated`, so its
questions were split over passes (`sequences` in `usage`):

```json request
{
  "state": "2026-10-14 07:02 camera2: dry leaf drift, no event\n2026-10-14 07:11 camera2: hawk silhouette upper-left, brief, then gone\n2026-10-14 07:42 camera2: hawk silhouette overhead, 2.3s, then gone\n2026-10-14 08:05",
  "questions": {
    "worth_checking": {
      "type": "noul",
      "instructions": "Is the High Shelf worth rechecking given it was raided twice?"
    },
    "trust": {
      "type": "noul",
      "instructions": "Is West Cache the only cache Tan fully trusts?"
    },
    "hawk_seen": {"type": "noul", "instructions": "Did camera 2 see a hawk on 2026-10-14?"},
    "verdict": {
      "type": "noul",
      "instructions": "Is the amberlight_fan post useful for Tan's task?"
    },
    "enough": {"type": "noul", "instructions": "Is the battery enough for tonight?"}
  }
}
```

```json answer
{
  "answers": {
    "worth_checking": {"type": "noul", "noul": 0.66},
    "trust": {"type": "noul", "noul": 0.525},
    "hawk_seen": {"type": "noul", "noul": 0.999},
    "verdict": {"type": "noul", "noul": 0.057},
    "enough": {"type": "noul", "noul": 0.412}
  },
  "usage": {"input_tokens": 452, "output_tokens": 0, "sequences": 2}
}
```

Tested by `tests/fixtures/cases/limits.jsonl`.

## When a request is refused

A request that doesn't follow these rules is refused before anything is
computed, with the reason. The server answers HTTP 400
with the reason in `error.message`; `gufo decide` exits with status 2 and
prints `Error: ` and the reason.

```json request
{
  "state": "Cache 14 under the beech root: 9 acorns, dug up?",
  "questions": {"q": {"type": "box"}}
}
```

```text refusal
Question 'q': type must be 'choice', 'noul' or 'score'
```

```json request
{
  "state": "Cache 14 under the beech root: 9 acorns, dug up?",
  "questions": {"q": {"type": "choice", "criteria": {}}}
}
```

```text refusal
Question 'q': 0 options; 1 to 255 are supported
```

Tested by `tests/fixtures/cases/refused.jsonl`.
