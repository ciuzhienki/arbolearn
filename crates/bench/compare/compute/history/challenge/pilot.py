"""Build the paired readout screen from the frozen full-batch learner."""

import argparse
import gzip
import hashlib
import itertools
import math
import struct
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path
from statistics import fmean, stdev

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(1, str(BASE / "retarget"))
import build
from readout import draw, rewards
from targets import BUDGETS, EPS, FIXED, digest, manifest, oracle, require, text

TASKS = ("dispatch", "reserve")
MODES = ("S", "J", "L")
PANELS = ("development", "screen")
N = 32
HEAD = struct.Struct("<4s4Q2B4B")
CLOCK = struct.Struct("<17Q")
RULES = (
    tuple(f"c{i}" for i in range(1, 10))
    + FIXED
    + tuple(f"table{n}" for n in (1, 2, 4, 8, 12))
)
FILES = ("development.gz", "screen.gz", "selected.tsv", "workflow.json")
SOURCES = (
    "task.rs",
    "learn.rs",
    "loss.rs",
    "average.rs",
    "records.py",
    "oracle.py",
    "retarget/build.py",
    "retarget/readout.py",
    "retarget/targets.py",
    "interpolation/worker.rs",
    *(
        f"challenge/{f}"
        for f in (
            "protocol.md",
            "seeds.tsv",
            "commitment.sha256",
            "pilot.py",
            "worker.rs",
            "tests.rs",
            "run.py",
            "review.py",
            "test_challenge.py",
        )
    ),
)


def source():
    path = HERE / "source.sha256"
    require(path.read_text() == manifest(BASE, SOURCES), "source drift")
    return digest(path)


def code():
    task = build.once(
        (BASE / "task.rs").read_text(),
        "update: usize",
        "update: usize, shifted: [bool;5]",
    )
    task = build.once(
        task,
        "let ticket = draw",
        "let p = if shifted[row/6] {0.6*p+0.2}else{p}; let ticket = draw",
    )
    learn = build.once(
        (BASE / "learn.rs").read_text(),
        "TRAIN]) -> Metrics {",
        "TRAIN], observe: impl FnOnce([Row;TRAIN])) -> Metrics {",
    )
    learn = build.once(
        learn,
        "let mut gradient = [0.; PARAMS];",
        """if self.step.is_multiple_of(28) {
        observe(std::array::from_fn(|i|current[i].q));
    }
    let mut gradient = [0.; PARAMS];""",
    )
    old = (BASE / "interpolation/worker.rs").read_text()
    planner = (
        old[old.index("const RULES") : old.index("fn empirical")]
        + old[old.index("fn optimal") : old.index("fn choose")]
    )
    return (
        "".join(
            f"#[allow(dead_code)]\nmod {name} {{\n{body}\n}}\n"
            for name, body in (("task", task), ("learn", learn))
        )
        + planner
        + (HERE / "worker.rs").read_text()
    )


def compile_worker(exe, test=False, lint=False):
    subprocess.run(
        [
            "clippy-driver" if lint else "rustc",
            *build.FLAGS,
            *(["--test"] if test else []),
            "--crate-name",
            "challenge",
            "-",
            "-o",
            exe.resolve(),
        ],
        cwd=HERE,
        input=code().encode(),
        check=True,
    )


def seeds(root, panel, task, index):
    prefix = f"challenge/{root}/{panel}/{task}/{index}/"
    return tuple(
        int.from_bytes(
            hashlib.sha256((prefix + r).encode("ascii")).digest()[:8], "little"
        )
        for r in ("replay", "initial", "switch", "local")
    )


def roots():
    require(
        (HERE / "commitment.sha256").read_text() == manifest(HERE, ("seeds.tsv",)),
        "root commitment",
    )
    pairs = [r.split("\t") for r in (HERE / "seeds.tsv").read_text().splitlines()]
    require(
        tuple(p for p, _ in pairs) == PANELS and len({r for _, r in pairs}) == 2,
        "panel roots",
    )
    seen = set()
    for panel, root in pairs:
        require(len(root) == 32 and len(bytes.fromhex(root)) == 16, "root size")
        for task, i in itertools.product(TASKS, range(N)):
            seen.update(seeds(root, panel, task, i))
    require(len(seen) == N * 16, "stream collision")
    return dict(pairs)


def pair(selected, task, t):
    return tuple(selected[task, t, key] for key in ("F", "B"))


def jobs(panel, root, selected):
    active = panel == "screen"
    require(bool(selected) == active, "selection order")
    for task, i in itertools.product(TASKS, range(N)):
        streams = seeds(root, panel, task, i)
        ids = (
            [j - 9 for t in BUDGETS for j in pair(selected, task, t)]
            if active
            else [255] * 4
        )
        for mode in MODES if active else MODES[:2]:
            yield (
                task,
                i,
                mode,
                streams,
                HEAD.pack(
                    b"CHL1", *streams, TASKS.index(task), MODES.index(mode), *ids
                ),
            )


@cache
def law(task, i, a, shift):
    p, r = oracle.law(task, i, a)
    r0 = r - p * rewards(task, i)
    if shift:
        p = 0.6 * p + 0.2
    require(0 < p < 1, "probability")
    return p, r0, rewards(task, i)


def value(task, mode, policy):
    n = len(policy)
    require(n in (24, 30) and max(policy) < 3, "invalid policy")
    start = 0 if n == 30 else 30
    v = [0.0] * (n + 2)
    mass = [1.0] * n + [0.0, 0.0]
    total = 0.0
    for i in range(n):
        p, base, r = law(task, start + i, policy[i], mode != "S")
        total += mass[i] * (base + p * r)
        if i % 6 < 4:
            j = i // 2 * 2 + 2
            mass[j] += 0.95 * mass[i] * (1 - p)
            mass[j + 1] += 0.95 * mass[i] * p
    for i in reversed(range(n)):
        p, base, r = law(task, start + i, policy[i], mode != "S")
        j = i // 2 * 2 + 2
        low, high = (v[j], v[j + 1]) if i % 6 < 4 else (0.0, 0.0)
        v[i] = base + (1 - p) * 0.95 * low + p * (r + 0.95 * high)
    require(abs(total - sum(v)) < 1e-11, "return mismatch")
    return total / n


def switches(mode, streams):
    if mode == "S":
        return (673,) * 5
    if mode == "J":
        return (169 + int(132 * draw(streams[2], 0)),) * 5
    return tuple(169 + int(132 * draw(streams[3], i)) for i in range(5))


def replay(task, policies, streams, times, t):
    def scores(step):
        def run(policy):
            v = [0.0] * 30
            for i in reversed(range(30)):
                a = policy[i]
                p, r0, b = law(task, i, a, step >= times[i // 6])
                y = int(draw(streams[0], 90 * (step - 1) + i * 3 + a) < p)
                v[i] = r0 + b * y + (0.95 * v[i // 2 * 2 + 2 + y] if i % 6 < 4 else 0.0)
            return math.fsum(v) / 30

        return run(policies[1]) - run(policies[0])

    width = t // 12
    return [scores(step) for step in range(t - 2 * width + 1, t + 1)]


def decode(folder, panel, root, selected, costs=None):
    active = panel == "screen"
    result = {}
    content = hashlib.sha256()
    with gzip.open(folder / (panel + ".gz"), "rb") as f:

        def read(n):
            b = f.read(n)
            require(len(b) == n, "truncated data")
            content.update(b)
            return b

        for task, i, mode, streams, packet in jobs(panel, root, selected):
            require(read(HEAD.size) == packet, "header mismatch")
            times = switches(mode, streams)
            for t in BUDGETS:
                policies = [read(54 if active else 30) for _ in RULES]
                anchors = [value(task, mode, x[:30]) for x in policies]
                if not active:
                    result[task, t, mode, i] = anchors
                    continue
                inside = [value(task, mode, x[30:]) for x in policies]
                previous = [read(30), read(30)]
                proxy = [read(30), read(30)]
                require(max(max(a) for a in previous + proxy) < 3, "bad proxy action")
                raw = replay(task, proxy, streams, times, t)
                checks = []
                width = t // 12
                for block in (0, 1):
                    layout = struct.Struct(f"<{width + 2}dB")
                    *diff, mean, se, choice = layout.unpack(read(layout.size))
                    direct = raw[block * width : (block + 1) * width]
                    require(
                        all(
                            abs(x - y) < 1e-12
                            for x, y in zip(diff, direct, strict=True)
                        ),
                        "paired replay",
                    )
                    require(
                        abs(fmean(direct) - mean) < 1e-12
                        and abs(stdev(direct) / math.sqrt(width) - se) < 1e-12,
                        "paired moments",
                    )
                    require(choice == int(mean > se + EPS), "switch threshold")
                    checks.append((choice, mean, se))
                originals = [policies[k][:30] for k in pair(selected, task, t)]
                diagnostic = []
                for candidates in (proxy, previous):
                    diagnostic.append(
                        value(task, mode, candidates[1])
                        - value(task, mode, candidates[0])
                    )
                for one, two in ((proxy, previous), (previous, originals)):
                    diagnostic.append(
                        sum(
                            x != y
                            for p, q in zip(one, two, strict=True)
                            for x, y in zip(p, q, strict=True)
                        )
                    )
                result[task, t, mode, i] = (anchors, inside, checks, diagnostic)
            clock = f.read(CLOCK.size)
            require(len(clock) == CLOCK.size, "truncated clock")
            ns = CLOCK.unpack(clock)
            if costs is not None:
                costs.append(ns)
            require(
                ns[8] > ns[0] and ns[-1] > 0 and (not active or min(ns) > 0), "timing"
            )
        require(not f.read(1), "extra records")
    return result, content.hexdigest()


def tune(data):
    expected = set(itertools.product(TASKS, BUDGETS, MODES[:2], range(N)))
    require(set(data) == expected, "development scope")
    selected = {}
    rows = [("task", "updates", "method", "readout", "mean", "positive_gain")]
    for task, t in itertools.product(TASKS, BUDGETS):
        samples = [
            data[task, t, s, i] for s, i in itertools.product(MODES[:2], range(N))
        ]
        means = [fmean(r[j] for r in samples) for j in range(len(RULES))]
        for name, ids in (
            ("single", range(9)),
            ("F", range(9, 16)),
            ("B", range(9, 16)),
            ("P", range(16, 21)),
        ):
            if name == "B":
                base = selected[task, t, "F"]
                scores = {
                    j: fmean(max(0, r[j] - r[base]) for r in samples)
                    for j in ids
                    if j != base
                }
            else:
                scores = {j: means[j] for j in ids}
            winner = max(scores.values())
            j = min(k for k, v in scores.items() if winner - v <= EPS)
            selected[task, t, name] = j
            rows.append(
                (task, t, name, RULES[j], means[j], scores[j] if name == "B" else "-")
            )
    return selected, text(rows)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--test", action="store_true")
    args.add_argument("--lint", action="store_true")
    options = args.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "worker"
        compile_worker(exe, options.test, options.lint)
        if options.test:
            subprocess.run([exe, "--test-threads=1"], check=True)
