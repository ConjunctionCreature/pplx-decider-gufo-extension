#!/usr/bin/env -S uv run --script
# /// script
# dependencies = []
# ///
"""Time gufo's /v1/systemone with this extension: how long one request takes, by text length, number of
questions, mode, locate and pictures, and how much a server answers when four requests arrive at once.

    bench.py (--gufo PATH | --image IMAGE) --model Q8_0.gguf --mmproj PATH --locate DIR [--reps 5] [--out FILE]

Each workload is sent once to warm up, then --reps times; the table shows the median and the range of the
client's wall time per request, and the prompt tokens the server reports (`usage.input_tokens`). A request that
fails stops the run: a failure is never a timing.
"""

import argparse
import base64
import hashlib
import json
import platform
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import FIXTURES, WIDTHS, Server, gguf_width, module_gufo

PICTURE = FIXTURES / "pictures/camera-hawk_overhead.jpg"


def text(words, seed=0):
    """Plain prose of about `words` words; the same arguments always give the same text."""
    lines = [
        f"Day {seed + i}: the squirrel checked cache {(seed + i) % 17}, found {(seed + i) % 5} acorns and saw "
        f"{['no one', 'a hawk', 'a crow', 'the neighbour'][(seed + i) % 4]} near the {['oak', 'fence', 'shed'][(seed + i) % 3]}."
        for i in range(words // 16 + 1)
    ]
    return " ".join(lines)


def noul(n):
    return {
        f"q{i}": {"type": "noul", "instructions": f"Was cache {i} raided?"}
        for i in range(n)
    }


def workloads():
    """(name, mode, request) for every timed workload."""
    picture = (
        "data:image/jpeg;base64," + base64.b64encode(PICTURE.read_bytes()).decode()
    )
    w = [
        (
            f"text ~{n} tokens, 1 yes/no question",
            "separate",
            {"state": text(n * 5 // 9), "questions": noul(1)},
        )
        for n in (512, 2048, 8192, 30000)
    ]
    # 20 words make 117 tokens a pass: under 128, so the short-pass tiles run.
    w.append(
        (
            "text ~117 tokens a pass, 8 yes/no questions, separate",
            "separate",
            {"state": text(20), "questions": noul(8)},
        )
    )
    for mode in ("separate", "isolated"):
        w.append(
            (
                f"text ~2048 tokens, 8 yes/no questions, {mode}",
                mode,
                {"state": text(1138), "questions": noul(8)},
            )
        )
    w.append(
        (
            "text ~2048 tokens, 1 locate question",
            "separate",
            {
                "state": text(1138),
                "questions": {
                    "where": {
                        "type": "locate",
                        "instructions": "Where does the text mention a hawk?",
                    }
                },
            },
        )
    )
    w.append(
        (
            "one picture, 1 yes/no question",
            "separate",
            {
                "state": "A camera picture.",
                "images": [picture],
                "questions": {
                    "bird": {"type": "noul", "instructions": "Is there a bird of prey?"}
                },
            },
        )
    )
    return w


def timed(server, request):
    t = time.perf_counter()
    status, body = server.ask(request)
    ms = (time.perf_counter() - t) * 1000
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {json.dumps(body)[:500]}")
    return ms, body["usage"]


def machine():
    """What the numbers were measured on: no host names, users, paths or times of day."""
    cpu = next(
        (
            l.split(":", 1)[1].strip()
            for l in Path("/proc/cpuinfo").read_text().splitlines()
            if l.startswith("model name")
        ),
        "",
    )
    temps = {}
    for h in Path("/sys/class/hwmon").glob("hwmon*"):
        if (h / "temp1_input").exists() and h.joinpath("name").exists():
            temps[h.joinpath("name").read_text().strip()] = (
                int((h / "temp1_input").read_text()) / 1000
            )
    prof = Path("/sys/firmware/acpi/platform_profile")
    return {
        "cpu": cpu,
        "kernel": platform.release(),
        "power_profile": prof.read_text().strip() if prof.exists() else None,
        "temperatures_c": temps,
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--gufo")
    how.add_argument("--image")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--locate", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out")
    a = ap.parse_args()
    commit = None
    if a.image:
        a.gufo, commit, problem = module_gufo(a.image, [a.model, a.mmproj, a.locate])
        if problem:
            sys.exit(f"FAIL: {problem}")
    name = WIDTHS[gguf_width(a.model)]
    report = {
        "model": name,
        "model_file": Path(a.model).name,
        "image": a.image,
        "extension_commit": commit,
        "date": time.strftime("%F"),
        "reps": a.reps,
        "machine_before": machine(),
        "workloads": [],
        "concurrency": [],
    }
    print(f"{name}, {Path(a.model).name}; extension {commit}; image {a.image}")
    by_mode = {}
    for wname, mode, req in workloads():
        by_mode.setdefault(mode, []).append((wname, req))
    for mode, items in by_mode.items():
        extra = ["--decider-mode", mode] if mode == "isolated" else []
        # 32768 mirrors kMaxTokens in src/runner.cpp.
        server = Server(
            [
                a.gufo,
                "--model",
                a.model,
                "--context",
                "32768",
                "--mmproj",
                a.mmproj,
                "--decider-locate",
                a.locate,
                *extra,
            ]
        )
        try:
            for wname, req in items:
                timed(server, req)  # warm-up
                runs = [timed(server, req) for _ in range(a.reps)]
                ms = [r[0] for r in runs]
                usage = runs[0][1]
                row = {
                    "workload": wname,
                    "mode": mode,
                    "input_tokens": usage["input_tokens"],
                    "passes": usage["sequences"],
                    "median_ms": round(statistics.median(ms), 1),
                    "min_ms": round(min(ms), 1),
                    "max_ms": round(max(ms), 1),
                    "request_sha256": hashlib.sha256(
                        json.dumps(req, sort_keys=True).encode()
                    ).hexdigest()[:16],
                }
                report["workloads"].append(row)
                print(
                    f"{row['median_ms']:9.1f} ms  ({row['min_ms']:.0f}-{row['max_ms']:.0f})  {row['input_tokens']:6d} tokens  {wname}",
                    flush=True,
                )
            if mode == "separate":
                for c in (1, 4):
                    reqs = [
                        {"state": text(1138, seed=1000 * k), "questions": noul(1)}
                        for k in range(c)
                    ]
                    timed(server, reqs[0])
                    groups = []
                    for _ in range(a.reps):
                        t = time.perf_counter()
                        with ThreadPoolExecutor(c) as ex:
                            res = list(
                                ex.map(lambda r, server=server: timed(server, r), reqs)
                            )
                        wall = time.perf_counter() - t
                        groups.append(
                            (
                                wall,
                                sum(u["input_tokens"] for _, u in res),
                                [m for m, _ in res],
                            )
                        )
                    row = {
                        "concurrent_requests": c,
                        "input_tokens_per_s": round(
                            statistics.median(tok / wall for wall, tok, _ in groups)
                        ),
                        "median_request_ms": round(
                            statistics.median(m for _, _, ms in groups for m in ms), 1
                        ),
                        "median_slowest_ms": round(
                            statistics.median(max(ms) for _, _, ms in groups), 1
                        ),
                    }
                    report["concurrency"].append(row)
                    print(
                        f"C{c}: {row['input_tokens_per_s']} prompt tokens/s together, {row['median_request_ms']} ms per request,"
                        f" {row['median_slowest_ms']} ms for the last one",
                        flush=True,
                    )
        finally:
            server.stop()
    report["machine_after"] = machine()
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
