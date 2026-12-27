# Benchmarks

AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`), 128 GB unified
memory, Linux 7.3.5. gufo 0.45.0's release runtime image
(`ghcr.io/gufo-org/toolboxes/gufo-runtime@sha256:1a01863b63d4342e5c0f2ca0fc2be33e152421cee1f3f1ffc2b1a37603d25946`),
with this extension installed as a module from commit `5c62ab3`. Each model's
Q8_0-bf16out file and its int4 file. Measured 2026-12-24 with `tests/bench.py`.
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

27B is pplx-decider-v1.3, Flash is pplx-decider-flash-v1.3; int4 is each
model's `-int4` file.

| Workload | Tokens | 27B | 27B int4 | Flash | Flash int4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text, 1 question | 516 | 1.08 s | 0.73 s | 0.18 s | 0.16 s |
| Text, 1 question | 1,887 | 3.34 s | 2.42 s | 0.53 s | 0.50 s |
| Text, 1 question | 7,484 | 13.2 s | 9.76 s | 2.42 s | 2.27 s |
| Text, 1 question | 27,520 | 56.8 s | 44.0 s | 11.6 s | 10.9 s |
| Short text, 8 questions, separate (8 passes of ~117 tokens) | 936 | 2.18 s | 1.77 s | 0.36 s | 0.32 s |
| Text, 8 questions, separate (8 passes) | 15,096 | 26.9 s | 19.5 s | 4.68 s | 4.36 s |
| Text, 8 questions, isolated (1 pass) | 2,062 | 3.76 s | 2.67 s | 0.63 s | 0.56 s |
| Text, 1 locate question | 1,881 | 3.57 s | 2.54 s | 0.65 s | 0.58 s |
| One picture, 1 question | 586 | 1.40 s | 1.07 s | 0.37 s | 0.36 s |

The slowest of the five runs was within 8% of the median on every row. The
int4 file is 1.2 to 1.5 times as fast on the 27B, and 1.03 to 1.13 times on
Flash. Reading speed is about level from 2,000 to 7,500 tokens: about 565
tokens a second on the 27B (770 int4), and 3,100 to 3,500 on Flash (3,300 to
3,750 int4). Below that, a fixed cost per request weighs more; at 27,500
tokens reading is slower (27B 485, int4 625; Flash 2,380, int4 2,520 tokens a
second).

## Several requests at once

Four different ~1,900-token requests sent together, against one at a time:

| Model | 1 at a time | 4 at once |
| --- | --- | --- |
| 27B | 562 tokens/s; 3.35 s each | 590 tokens/s; 8.47 s median, 13.6 s for the last |
| 27B int4 | 777 tokens/s; 2.43 s each | 807 tokens/s; 6.22 s median, 9.93 s for the last |
| Flash | 3,215 tokens/s; 0.59 s each | 3,327 tokens/s; 1.50 s median, 2.41 s for the last |
| Flash int4 | 3,439 tokens/s; 0.55 s each | 3,559 tokens/s; 1.41 s median, 2.25 s for the last |

gufo answers a decision model's requests one at a time, so each request waits
for the ones ahead of it. Sending four at once barely raises the total: 3% to
5% more tokens read a second across all four requests (27B: 562 to 590).

## Against a reference

N/A. gufo's method compares each model with a reference server (llama.cpp
for its text models). No other server runs these models; Perplexity's
`pplx_decider` package is a Python library, and was not timed on these
workloads.

## Conditions

A quiet machine: gufo.service stopped and no other container running.
The GPU clock was not fixed. The four files ran one after another, Flash
first, with `tests/run.py` between them. GPU (`amdgpu`) temperature before and
after each: Flash 35 and 50 °C, Flash int4 54 and 55 °C, 27B 54 and 54 °C,
27B int4 50 and 51 °C.

The raw results, with the machine details `bench.py` records, are JSON files written
by `bench.py --out`; to measure again:

```sh
python3 tests/bench.py --image "$IMAGE" --model "$MODEL" --mmproj "$MMPROJ" \
  --locate "$LOCATE" --out bench.json
```
