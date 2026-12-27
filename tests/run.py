#!/usr/bin/env -S uv run --script
# /// script
# dependencies = []
# ///
"""Check gufo against Perplexity's answers, section by section of the how-to guide.

Works on pplx-decider-v1.3 (27B) and pplx-decider-flash-v1.3: the model file's width picks which of
Perplexity's answers a case holds ("perplexity" for the 27B, "flash" for Flash).

Every section of docs/how-to.md that ends with "Tested by `tests/fixtures/cases/NAME.jsonl`." is one
check; its feature claim is that file's row in docs/fidelity.md. It passes when:

- every request in that file gets Perplexity's answer (or its refusal) from gufo,
  through both `gufo decide` and `gufo serve decision`;
- every request the section shows, and every request a docs/fidelity.md section
  "Shown from `tests/fixtures/cases/NAME.jsonl`." shows, is one of those cases, and the
  answer shown is Perplexity's, rounded to 3 decimals.

A section whose only differences are ones the rules allow prints `pass, changed confidence`, not `FAIL`: numbers
more than 0.02 from Perplexity's, or an answer that changed at a knife edge (Perplexity's top two choices
within 0.04, or a locate span within 0.05 of the 0.5 cut-off). Each one is listed underneath.

    run.py --gufo PATH --model Q8_0.gguf --locate DIR --mmproj PATH [--out DIR] [--only SETUP]
    run.py --image IMAGE --model ...   (installs this checkout into gufo's image as a module first)

A missing model file or picture is a skip (exit 77), never a pass.
"""

import argparse
import atexit
import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

TESTS = Path(__file__).resolve().parent
FIXTURES = TESTS / "fixtures"
REPO = TESTS.parent
GUIDE = REPO / "docs/how-to.md"
FIDELITY = REPO / "docs/fidelity.md"
# How close is close enough; tests/README.md "Changed confidence" has the gaps seen.
GAP = 0.02  # probabilities, confidence and span scores
CUTOFF, NEAR = (
    0.5,
    0.05,
)  # a locate span may be missing or extra only this near the cut-off
SHOWN = 0.0005 + 1e-9  # the guide rounds to 3 decimals
ALLOWED = re.compile(r" \(off by (\d+\.\d+)\)$")  # ends a difference the rules allow
SETUPS = {
    # name: options gufo loads the model with
    "separate": [],
    "isolated": ["--decider-mode", "isolated"],
    "locate": ["--decider-locate", "{locate}"],
    "picture": ["--mmproj", "{mmproj}"],
    # A 256-token limit, so requests need more than one pass. Only isolated
    # mode groups questions, so only it splits them; locate always does.
    # Names the folder's locate_config.json, as gufo model install does.
    "short": [
        "--decider-mode",
        "isolated",
        "--mmproj",
        "{mmproj}",
        "--decider-locate",
        "{locate}/locate_config.json",
    ],
}
# Default 32768 below mirrors kMaxTokens in src/runner.cpp.
CONTEXT = {"short": 256}
MIME = {
    ".png": "png",
    ".jpg": "jpeg",
    ".webp": "webp",
    ".gif": "gif",
    ".bmp": "bmp",
    ".tif": "tiff",
}
SERVER_SAME = "the server gives the same answers as the command line"
SERVER_NEXT = "after refusing a request, the server still answers the next one"
README = "each request in the README gets the answer the README shows"
README_FLASH = "each request in the README gets an answer to each of its questions (the README shows the 27B's numbers)"
WIDTHS = {5120: "pplx-decider-v1.3", 2560: "pplx-decider-flash-v1.3"}


def gguf_width(path):
    """The model's width (`<arch>.embedding_length`) from a GGUF file's header, or None."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:

        def u(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def skip(kind):
            if kind == 8:
                f.seek(u("Q"), 1)
            elif kind == 9:
                inner, n = u("I"), u("Q")
                if inner in sizes:
                    f.seek(sizes[inner] * n, 1)
                else:
                    for _ in range(n):
                        skip(inner)
            else:
                f.seek(sizes[kind], 1)

        if f.read(4) != b"GGUF":
            return None
        u("I"), u("Q")  # version, tensor count
        for _ in range(u("Q")):
            key = f.read(u("Q")).decode()
            kind = u("I")
            if key.endswith(".embedding_length") and kind == 4:
                return u("I")
            skip(kind)
    return None


def reason(case):
    """The refusal reason gufo must give, with Perplexity's max_length setting named as gufo's --context."""
    return case["reason"].replace("raise max_length", "raise --context")


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def close(a, b, gap=GAP):
    return abs(a - b) <= gap


def compare_answer(request, got, want, gap=GAP, allow=True):
    """Return a list of differences between gufo's answer and Perplexity's; empty means they match."""
    try:
        return _compare(request, got, want, gap, allow and gap == GAP)
    except (
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
    ) as err:  # a missing field or the wrong shape
        return [f"the answer has the wrong shape ({type(err).__name__}: {err})"]


def _compare(request, got, want, gap, allow):
    diff = []

    def number(line, g, w):
        """A number outside the gap: allowed against Perplexity, an error elsewhere (the guide, the server)."""
        diff.append(f"{line} (off by {abs(g - w):.3f})" if allow else line)

    if list(got.get("answers", {})) != list(want["answers"]):
        return [
            f"questions or their order differ: {list(got.get('answers', {}))} != {list(want['answers'])}"
        ]
    if got.get("usage") != want["usage"]:
        diff.append(f"usage {got.get('usage')} != {want['usage']}")
    for name, w in want["answers"].items():
        g = got["answers"][name]
        if g.get("type") != w["type"]:
            diff.append(f"{name}: type {g.get('type')} != {w['type']}")
            continue
        if w["type"] == "noul" and not close(g["noul"], w["noul"], gap):
            number(
                f"{name}: noul {g['noul']:.4f} != {w['noul']:.4f}", g["noul"], w["noul"]
            )
        if w["type"] in ("choice", "score"):
            if list(g["probabilities"]) != list(w["probabilities"]):
                diff.append(
                    f"{name}: options {list(g['probabilities'])} != {list(w['probabilities'])}"
                )
                continue
            for k, p in w["probabilities"].items():
                if not close(g["probabilities"][k], p, gap):
                    number(
                        f"{name}: {k} {g['probabilities'][k]:.4f} != {p:.4f}",
                        g["probabilities"][k],
                        p,
                    )
            if not close(g["confidence"], w["confidence"], gap):
                number(
                    f"{name}: confidence {g['confidence']:.4f} != {w['confidence']:.4f}",
                    g["confidence"],
                    w["confidence"],
                )
        if w["type"] == "choice":
            own = max(g["probabilities"], key=g["probabilities"].get)
            ranked = sorted(
                w["probabilities"], key=w["probabilities"].get, reverse=True
            )
            near_tie = (
                len(ranked) > 1
                and w["probabilities"][ranked[0]] - w["probabilities"][ranked[1]]
                <= 2 * gap
            )
            if g["choice"] != own:
                diff.append(
                    f"{name}: choice {g['choice']} is not its own most likely option {own}"
                )
            elif g["choice"] != w["choice"]:
                if (
                    near_tie and g["choice"] in ranked[:2]
                ):  # allowed, but counted: a near tie changed the winner
                    number(
                        f"{name}: choice {g['choice']} != {w['choice']}, Perplexity's top two within {2 * gap}",
                        w["probabilities"][g["choice"]],
                        w["probabilities"][w["choice"]],
                    )
                else:
                    diff.append(f"{name}: choice {g['choice']} != {w['choice']}")
        if w["type"] == "score":
            if g["legend"] != w["legend"]:
                diff.append(f"{name}: legend {g['legend']} != {w['legend']}")
            # The score is the probability-weighted level, so each probability's gap can move it by up to its level number.
            if not close(g["score"], w["score"], gap * (len(w["legend"]) - 1)):
                number(
                    f"{name}: score {g['score']:.4f} != {w['score']:.4f}",
                    g["score"],
                    w["score"],
                )
        if w["type"] == "locate":
            state = request["state"]
            G = {(s["start"], s["end"]): s for s in g["spans"]}
            W = {(s["start"], s["end"]): s for s in w["spans"]}
            for s in G.values():
                if state[s["start"] : s["end"]] != s["text"]:
                    diff.append(
                        f"{name}: span text {s['text']!r} is not at {s['start']}..{s['end']}"
                    )
            for key in G.keys() & W.keys():
                if G[key]["text"] != W[key]["text"]:
                    diff.append(
                        f"{name}: span text {G[key]['text']!r} != {W[key]['text']!r}"
                    )
                elif not close(G[key]["score"], W[key]["score"], gap):
                    a, b = G[key]["score"], W[key]["score"]
                    number(
                        f"{name}: span {W[key]['text']!r} score {a:.4f} != {b:.4f}",
                        a,
                        b,
                    )
            near = (
                NEAR if gap == GAP else 0
            )  # the guide shows every span Perplexity found
            for key in G.keys() ^ W.keys():
                s = G.get(key) or W[key]
                what = f"{name}: span {s['text']!r} ({s['score']:.2f}) {'extra' if key in G else 'missing'}"
                if abs(s["score"] - CUTOFF) > near:
                    diff.append(what)
                else:  # allowed, but counted: a span near the cut-off fell on the other side
                    number(f"{what}, within {near} of the cut-off", s["score"], CUTOFF)
    return diff


class Server:
    """`gufo serve decision` on a free port of this machine's loopback."""

    def __init__(self, cmd):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = tempfile.TemporaryFile()  # noqa: SIM115 -- closed in stop()
        self.proc = subprocess.Popen(
            [
                cmd[0],
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "decision",
                *cmd[1:],
                "--served-model-name",
                "pplx-decider",
            ],
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.log.seek(0)
                raise RuntimeError(
                    "gufo serve exited: "
                    + self.log.read().decode(errors="replace")[-2000:]
                )
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/ready", timeout=5)
                return
            except (urllib.error.URLError, OSError):
                time.sleep(1)
        raise RuntimeError("gufo serve was not ready after 600 s")

    def ask(self, request):
        """Return (status, body) for one request."""
        body = json.dumps(
            {"model": "pplx-decider", **request}
            if isinstance(request, dict)
            else request
        ).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/systemone",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=1200) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=60)
        self.log.close()


def cli_answers(cmd, requests):
    """Answer good requests with one `gufo decide --jsonl` run."""
    stdin = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
    p = subprocess.run(
        [cmd[0], "decide", *cmd[1:], "--jsonl"],
        check=False,
        input=stdin,
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"gufo decide exited {p.returncode}: {p.stderr[-2000:]}")
    return [json.loads(line) for line in p.stdout.splitlines()]


def cli_refusal(cmd, request):
    """Return (exit status, reason) for one request `gufo decide` should refuse."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as f:
        json.dump(request, f, ensure_ascii=False)
        f.flush()
        p = subprocess.run(
            [cmd[0], "decide", *cmd[1:], "--request", f.name],
            check=False,
            capture_output=True,
            text=True,
        )
    m = re.findall(r"Error: (.*)", p.stderr)
    return p.returncode, m[-1].strip() if m else p.stderr.strip()[-300:]


def blocks(text):
    """The request blocks in markdown text, each with the answer or refusal block after it."""
    found = re.findall(
        r"```json request\n(.*?)```\s*```(json answer|text refusal)\n(.*?)```",
        text,
        re.DOTALL,
    )
    return [
        (json.loads(r), kind, a.strip() if kind == "text refusal" else json.loads(a))
        for r, kind, a in found
    ]


def readme_examples(text):
    """The README's copy-paste `curl ... -d 'REQUEST'` commands, each with the answer block after it."""
    found = re.findall(
        r"```sh\ncurl [^`]*?-d '(.*?)'\n```\s*.*?```json answer\n(.*?)```",
        text,
        re.DOTALL,
    )
    return [(json.loads(r), json.loads(a)) for r, a in found]


def guide_sections():
    """[(heading, cases file, feature claim, section text)] for each tested section of the guide.

    The feature claim is the file's row in docs/fidelity.md; the section text includes any fidelity
    section shown from the same file, so its examples are checked too."""
    fidelity = FIDELITY.read_text(encoding="utf-8")
    claims = dict(
        re.findall(
            r"^\| `(tests/fixtures/cases/[\w-]+\.jsonl)` \| (.+?) \|$",
            fidelity,
            re.MULTILINE,
        )
    )
    shown = {}
    for part in re.split(r"^## ", fidelity, flags=re.MULTILINE)[1:]:
        m = re.search(
            r"^Shown from `(tests/fixtures/cases/[\w-]+\.jsonl)`\.$", part, re.MULTILINE
        )
        if m:
            shown[m[1]] = shown.get(m[1], "") + part
    out = []
    for part in re.split(
        r"^## ", GUIDE.read_text(encoding="utf-8"), flags=re.MULTILINE
    )[1:]:
        m = re.search(
            r"^Tested by `(tests/fixtures/cases/[\w-]+\.jsonl)`\.$", part, re.MULTILINE
        )
        if m:
            claim = claims.get(
                m[1], f"(no feature claim for {m[1]} in docs/fidelity.md)"
            )
            out.append(
                (part.splitlines()[0].strip(), m[1], claim, part + shown.pop(m[1], ""))
            )
    out += [
        (
            f"docs/fidelity.md shows {f}",
            f,
            "(no guide section is tested by this file)",
            text,
        )
        for f, text in shown.items()
    ]
    return out


def without_images(request):
    return (
        {k: v for k, v in request.items() if k != "images"}
        if isinstance(request, dict)
        else request
    )


def check_shown(section, cases):
    """Each request the section shows is one of its cases, and the answer shown is Perplexity's, rounded."""
    fails = []
    for i, (req, kind, shown) in enumerate(blocks(section)):
        what = f"guide example {i + 1}"
        # The guide names each picture's file instead of showing its bytes.
        shown_pictures = (
            [
                re.fullmatch(r"<tests/fixtures/(.+) as a data: link>", x)[1]
                for x in req.get("images", [])
            ]
            if isinstance(req, dict)
            else []
        )
        match = [
            c
            for c in cases
            if without_images(c["request"]) == without_images(req)
            and c.get("pictures", []) == shown_pictures
        ]
        if len(match) != 1:
            fails.append(f"{what}: matches {len(match)} cases in its file, not 1")
            continue
        c = match[0]
        if kind == "text refusal":
            if "reason" not in c or shown != reason(c):
                fails.append(f"{what}: refusal shown {shown!r} != {c.get('reason')!r}")
        elif "reason" in c:
            fails.append(f"{what}: shows an answer, but gufo refuses this request")
        else:
            fails += [
                f"{what}: {d}"
                for d in compare_answer(c["request"], shown, c["perplexity"], SHOWN)
            ]
    return fails


def built_from(gufo):
    """(commit, problem): the commit of this extension gufo says it was built from; problem is "" when it can be trusted."""
    p = subprocess.run(
        [gufo, "diagnose", "--section", "extensions", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if p.returncode:
        return "", f"gufo diagnose exited {p.returncode}: {p.stderr[-500:]}"
    ext = next(
        (
            e
            for e in json.loads(p.stdout)["builtExtensions"]
            if e["name"] == "pplx_decider"
        ),
        None,
    )
    if ext is None:
        return "", "this gufo has no pplx_decider extension"
    if not ext.get("revision"):
        return (
            "",
            "gufo has no commit for the extension, so it was built from a folder, not a commit",
        )
    if ext.get("dirty", True):
        return ext[
            "revision"
        ], "the extension had uncommitted changes when gufo was built"
    return ext["revision"], ""


def module_gufo(image, paths):
    """(gufo command, commit, problem): installs this checkout as a module into a scratch store, the way the
    README does (`gufo extension install`), and returns a command that runs gufo from IMAGE with it.
    gufo reports no commit for a module, so the commit is the checkout's, and only a clean checkout is used."""
    git = lambda *a: subprocess.run(
        ["git", "-C", str(REPO), *a], check=False, capture_output=True, text=True
    ).stdout.strip()
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain"):
        return None, commit, "the checkout has uncommitted changes"
    tmp = Path(tempfile.mkdtemp(prefix="pplx-decider-test-"))
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    (tmp / "home").mkdir()
    run = [
        "podman",
        "run",
        "--rm",
        "-i",
        "--network",
        "host",
        "--userns",
        "keep-id",
        "--user",
        str(os.getuid()),
        "--device",
        "/dev/kfd",
        "--device",
        "/dev/dri",
        "--group-add",
        "keep-groups",
        "--security-opt",
        "seccomp=unconfined",
        "--ulimit",
        "memlock=-1",
        "--memory",
        "16g",
        "-e",
        f"HOME={tmp}/home",
        "-e",
        f"GUFO_EXTENSIONS_DIR={tmp}/store",
        "-v",
        "/tmp:/tmp",
        "-v",
        f"{REPO}:/ext:ro",
    ]
    for d in sorted({str(Path(x).resolve().parent) for x in paths}):
        run += ["-v", f"{d}:{d}:ro"]
    run.append(image)
    p = subprocess.run(
        [*run, "gufo", "extension", "install", "--yes", "/ext"],
        check=False,
        capture_output=True,
        text=True,
    )
    if p.returncode:
        return (
            None,
            commit,
            f"gufo extension install exited {p.returncode}: {(p.stdout + p.stderr)[-1500:]}",
        )
    shim = tmp / "gufo"
    shim.write_text(f'#!/bin/sh\nexec {shlex.join(run)} gufo "$@"\n')
    shim.chmod(0o755)
    return str(shim), commit, ""


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument(
        "--gufo", help="a gufo binary built with this extension from a commit"
    )
    how.add_argument(
        "--image",
        help="gufo's container image; the test installs this checkout into it as a module",
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--locate", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--out", help="folder for gufo's raw answers")
    ap.add_argument("--only", help="run one setup")
    a = ap.parse_args()
    for p in (a.model, a.mmproj, a.locate):
        if not Path(p).exists():
            print(f"skipped: {p} is missing")
            sys.exit(77)
    width = gguf_width(a.model)
    if width not in WIDTHS:
        print(f"FAIL: {a.model} is neither pplx-decider model (width {width})")
        sys.exit(2)
    flash = WIDTHS[width] == "pplx-decider-flash-v1.3"
    sections = guide_sections()
    results = {}  # check name -> list of failure lines; empty list = all passed

    def record(check, what, fails):
        results.setdefault(check, [])
        results[check] += [f"{what}: {f}" for f in fails]

    cases = []
    for heading, path, _, text in sections:
        rs = rows(REPO / path)
        for c in rs:
            c["section"] = heading
        cases += rs
        record(
            heading, "the guide", check_shown(text, rs)
        )  # the guide shows the 27B's answers
        if flash:
            for c in rs:
                c.update(c.pop("flash"))
    for path in sorted((FIXTURES / "cases").glob("*.jsonl")):
        if f"tests/fixtures/cases/{path.name}" not in {s[1] for s in sections}:
            record(
                f"tests/fixtures/cases/{path.name}",
                "the guide",
                ["no section of the guide is tested by this file"],
            )
    readme = README_FLASH if flash else README
    for p in sorted({p for c in cases for p in c.get("pictures", [])}):
        if not (FIXTURES / p).exists():
            print(f"skipped: {FIXTURES / p} is missing")
            sys.exit(77)
    for (
        c
    ) in cases:  # pictures are kept as files; the request carries them as data: links
        if "pictures" in c:
            c["request"]["images"] = [
                f"data:image/{MIME[Path(p).suffix]};base64,"
                + base64.b64encode((FIXTURES / p).read_bytes()).decode()
                for p in c["pictures"]
            ]
    if a.image:
        print(f"gufo from image {a.image}")
        a.gufo, commit, problem = module_gufo(a.image, [a.model, a.mmproj, a.locate])
        print(
            f"{'FAIL' if problem else 'pass'}: gufo has this extension installed as a module from commit"
            f" {commit or '(none)'}, with no uncommitted changes",
            flush=True,
        )
    else:
        print(
            f"gufo {a.gufo} sha256 {hashlib.sha256(Path(a.gufo).read_bytes()).hexdigest()[:16]}"
        )
        commit, problem = built_from(a.gufo)
        print(
            f"{'FAIL' if problem else 'pass'}: gufo was built from commit {commit or '(none)'} of this extension,"
            " with no uncommitted changes",
            flush=True,
        )
    if problem:
        print("    " + problem)
        sys.exit(2)
    print(
        f"model {Path(a.model).name}, {Path(a.model).stat().st_size} bytes, {WIDTHS[width]}; started {time.strftime('%F %T %Z')}",
        flush=True,
    )
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    for setup, extra in SETUPS.items():
        if a.only and setup != a.only:
            continue
        group = [c for c in cases if c["setup"] == setup]
        if not group:
            continue
        cmd = [
            a.gufo,
            "--model",
            a.model,
            "--context",
            str(CONTEXT.get(setup, 32768)),
            *[x.format(locate=a.locate, mmproj=a.mmproj) for x in extra],
        ]
        print(f"setup {setup}: {len(group)} requests", flush=True)
        good = [c for c in group if "reason" not in c]
        bad = [c for c in group if "reason" in c]
        raw = {}
        # The command line.
        for c, got in zip(
            good, cli_answers(cmd, [c["request"] for c in good]), strict=True
        ):
            raw[c["case"] + " (command line)"] = got
            record(
                c["section"],
                c["case"] + " (command line)",
                compare_answer(c["request"], got, c["perplexity"]),
            )
            if setup == "short":  # otherwise the request doesn't test splitting at all
                passes = (got.get("usage") or {}).get("sequences", 0)
                record(
                    c["section"],
                    c["case"] + " (passes)",
                    []
                    if passes > 1
                    else [
                        f"answered in {passes} pass, so this request doesn't test splitting"
                    ],
                )
        for c in bad:
            status, reason_text = cli_refusal(cmd, c["request"])
            raw[c["case"] + " (command line)"] = {
                "status": status,
                "reason": reason_text,
            }
            fails = [] if status == 2 else [f"exit status {status}, not 2"]
            if reason_text != reason(c):
                fails.append(f"reason {reason_text!r} != {reason(c)!r}")
            record(c["section"], c["case"] + " (command line)", fails)
        # The server: every request, refusals mixed in, and a good one after each refusal.
        server = Server(cmd)
        try:
            for c in group:
                status, body = server.ask(c["request"])
                raw[c["case"] + " (server)"] = body
                if "reason" not in c:
                    fails = (
                        [f"HTTP {status}"]
                        if status != 200
                        else compare_answer(c["request"], body, c["perplexity"])
                    )
                    record(c["section"], c["case"] + " (server)", fails)
                    cli = raw[c["case"] + " (command line)"]
                    record(
                        SERVER_SAME,
                        c["case"],
                        [f"HTTP {status}"]
                        if status != 200
                        else compare_answer(c["request"], body, cli, allow=False),
                    )
                else:
                    msg = body.get("error", {}).get("message")
                    fails = ([] if status == 400 else [f"HTTP {status}, not 400"]) + (
                        [] if msg == reason(c) else [f"reason {msg!r} != {reason(c)!r}"]
                    )
                    record(c["section"], c["case"] + " (server)", fails)
                    if good:
                        s2, b2 = server.ask(good[0]["request"])
                        record(
                            SERVER_NEXT,
                            c["case"],
                            []
                            if s2 == 200 and "answers" in b2
                            else [f"next good request got HTTP {s2}"],
                        )
            if (
                setup == "isolated"
            ):  # the README check runs once, in the mode its examples use
                try:
                    pairs = readme_examples(
                        (REPO / "README.md").read_text(encoding="utf-8")
                    )
                except ValueError as err:  # a code block that is not JSON
                    pairs = []
                    record(
                        readme, "README", [f"cannot read the README's examples: {err}"]
                    )
                record(
                    readme, "README", [] if pairs else ["the README shows no request"]
                )
                for i, (req, ans) in enumerate(pairs):
                    status, body = server.ask(req)
                    if status != 200:
                        fails = [f"HTTP {status}"]
                    elif flash:
                        got = {
                            k: v.get("type") for k, v in body.get("answers", {}).items()
                        }
                        want = {k: v["type"] for k, v in ans["answers"].items()}
                        fails = [] if got == want else [f"answered {got}, not {want}"]
                    else:
                        fails = compare_answer(req, body, ans)
                    record(readme, f"README example {i + 1}", fails)
        finally:
            server.stop()
        if out:
            (out / f"{setup}.json").write_text(
                json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8"
            )

    checks = [(h, p) for h, _, p, _ in sections] + [
        (k, "") for k in results if k.startswith("tests/fixtures/cases/")
    ]
    checks += [(SERVER_SAME, ""), (SERVER_NEXT, ""), (readme, "")]
    failed = changed = skipped = 0
    for name, claim in checks:
        title = f"{name}: {claim}" if claim else name
        fails = results.get(name, [])
        ran = (
            name in results
            and any(not f.startswith("the guide:") for f in fails)
            or any(
                c["section"] == name
                for c in cases
                if not a.only or c["setup"] == a.only
            )
        )
        if name in (SERVER_SAME, SERVER_NEXT, readme):
            ran = name in results
        if not ran:
            print(f"{'not run' if a.only else 'FAIL'}: {title}")
            skipped += bool(a.only)
            if not a.only:
                print("    no request checked this; are the case files complete?")
                failed += 1
            continue
        gaps = [float(m[1]) for f in fails if (m := ALLOWED.search(f))]
        if fails and len(gaps) == len(fails):
            changed += 1
            print(f"pass, changed confidence: {title}")
            print(
                f"    {len(gaps)} changes the rules allow (more than {GAP} off, or an answer flipped at a near tie),"
                f" largest {max(gaps):.3f}"
            )
        else:
            failed += bool(fails)
            print(f"{'FAIL' if fails else 'pass'}: {title}")
            fails = sorted(
                fails, key=lambda f: bool(ALLOWED.search(f))
            )  # wrong answers first
        for f in fails[:10]:
            print("    " + f)
        if len(fails) > 10:
            print(f"    ... {len(fails) - 10} more")
    print(
        f"{len(checks) - failed - changed - skipped} of {len(checks)} checks pass, {changed} pass with changed confidence, {failed} fail"
        + (f", {skipped} not run" if skipped else "")
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
