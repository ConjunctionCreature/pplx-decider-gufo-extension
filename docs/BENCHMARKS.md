# Benchmarks

AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`), 128 GB unified
memory, Linux 7.3.5. gufo 0.40.0's release runtime image
(`ghcr.io/gufo-org/toolboxes/gufo-runtime@sha256:5879bce86eafb25d8fcd2e60098461487b44084f5d31fd932ebf772038e7afec`),
with this extension installed as a module from commit `3131804` (0.1.1). Q8_0-bf16out
model files. Measured 2026-12-08 with `tests/bench.py`.
[Quality](QUALITY.md) · [Tests](../tests/README.md) · [Conformance](CONFORMANCE.md)

## Workload

`gufo serve decision --context 32768` over HTTP (`/v1/systemone`), one server
per mode. Each workload is sent once to warm up, then 5 times; the tables show
the median time of the whole HTTP request, as a client sees it. Tokens are the
server's `usage.input_tokens`. The text is made-up prose, the same for every
run (`bench.py` builds it); each question is a yes/no question unless the row
says otherwise. The picture is a 960×548 JPEG of 241 KB
(`tests/fixtures/pictures/camera-hawk_overhead.jpg`).

In `separate` mode the model reads the text once per question; in `isolated`
mode it reads the text once and answers every question in that pass.

## Served request

| Workload | Tokens | pplx-decider-v1.3 | pplx-decider-flash-v1.3 |
| --- | ---: | ---: | ---: |
| Text, 1 question | 516 | 1.09 s | 0.19 s |
| Text, 1 question | 1,887 | 3.35 s | 0.54 s |
| Text, 1 question | 7,484 | 13.4 s | 2.48 s |
| Text, 1 question | 27,520 | 59.8 s | 12.7 s |
| Text, 8 questions, separate (8 passes) | 15,096 | 27.1 s | 4.74 s |
| Text, 8 questions, isolated (1 pass) | 2,062 | 3.78 s | 0.63 s |
| Text, 1 locate question | 1,881 | 3.53 s | 0.64 s |
| One picture, 1 question | 586 | 1.41 s | 0.37 s |

The slowest of the five runs was within 10% of the median on every row.
Reading speed is about level from 2,000 to 7,500 tokens (about 560 tokens a second
on the 27B; 3,000 to 3,500 on Flash). Below that, a fixed cost per request
weighs more; at 27,500 tokens reading is slower (460 and 2,168 tokens a second).

## Several requests at once

Four different ~1,900-token requests sent together, against one at a time:

| Requests at once | pplx-decider-v1.3 | pplx-decider-flash-v1.3 |
| ---: | ---: | ---: |
| 1 | 557 tokens/s; 3.38 s each | 3,167 tokens/s; 0.60 s each |
| 4 | 582 tokens/s; 8.62 s median, 13.8 s for the last | 3,293 tokens/s; 1.52 s median, 2.43 s for the last |

gufo 0.40.0 runs decision requests one after another, so sending four at once
adds little speed (4% more tokens a second on both models, from less idle
time between requests): each request waits for the ones ahead of it.

## Against a reference

N/A. gufo's method compares each model with a reference server (llama.cpp
for its text models). No other server runs these models; Perplexity's
`pplx_decider` package is a Python library, and was not timed on these
workloads.

## Conditions

A quiet machine: gufo.service stopped and no other container running.
The GPU clock was not fixed. GPU (`amdgpu`) temperature: 34 °C before the 27B run
and 47 °C before Flash, which started straight after it; 57 and 55 °C at the
end.

The raw results, with the machine details `bench.py` records, are JSON files written
by `bench.py --out`; to measure again:

```sh
python3 tests/bench.py --image "$IMAGE" --model "$MODEL" --mmproj "$MMPROJ" \
  --locate "$LOCATE" --out bench.json
```
