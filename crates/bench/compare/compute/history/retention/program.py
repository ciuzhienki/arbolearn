"""Bind the screen worker to three schedules and commit each request."""

import argparse
import hashlib
import itertools
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(1, str(BASE / "memory"))
import memory as m
from targets import EPS, digest, manifest, require, text

PANELS = {"development": 128, "validation": 32, "a": 512, "b": 512}
BLIND = ("a", "b")
MODES = ("S", "J", "L")
KEY = ("task", "visible", "updates")
FORECASTS = {"F": range(8), "C": [7], "A": [9], "M": [8], "K": range(8)}
FILES = (
    *(p + s for p in PANELS for s in (".gz", ".json")),
    "selected.tsv",
    "workflow.json",
)
SOURCES = (
    *(s for s in m.SOURCES if not s.startswith("memory/")),
    *(
        f"memory/{s}"
        for s in (
            "protocol.md",
            "memory.py",
            "window.rs",
            "screen.rs",
            "seeds.tsv",
            "commitment.sha256",
        )
    ),
    *(
        f"retention/{s}"
        for s in (
            "protocol.md",
            "commitment.sha256",
            "seeds.tsv",
            "program.py",
            "worker.rs",
            "tests.rs",
            "execute.py",
            "run.py",
            "data.py",
            "review.py",
            "test_retention.py",
        )
    ),
)
FLAGS = [*m.build.FLAGS, "-C", "strip=symbols"]


def source():
    lock = HERE / "source.sha256"
    require(lock.read_text() == manifest(BASE, SOURCES), "source drift")
    return digest(lock)


def code():
    prefix, sep, _ = m.build.source().partition("// The build helper binds")
    require(bool(sep), "missing shared learner")
    task = m.build.once(
        (BASE / "task.rs").read_text(),
        "update: usize",
        "update: usize, change: [bool; 5]",
    )
    task = m.build.once(
        task,
        "let ticket = draw",
        "let p = if change[row / 6] {0.6 * p + 0.2} else {p}; let ticket = draw",
    )
    screen, sep, _ = (
        (m.HERE / "screen.rs").read_text().partition("    fn run(&mut self, task: Task")
    )
    require(bool(sep), "missing screen trainer")
    screen = m.build.once(
        screen, "mod window;", '#[path="../memory/window.rs"] mod window;'
    )
    return (
        prefix
        + "#[allow(dead_code)]\nmod task {\n"
        + task
        + "\n}\n"
        + screen
        + "}\n"
        + (HERE / "worker.rs").read_text()
    )


def compile_worker(exe, test=False, lint=False, linker=None):
    cmd = [
        "clippy-driver" if lint else "rustc",
        *FLAGS,
        *(["--test"] if test else []),
        "--remap-path-prefix",
        f"{Path.home()}=/build",
        "--crate-name",
        "retention",
        "-",
        "-o",
        exe.resolve(),
    ]
    if linker:
        cmd.extend(
            [
                "--target",
                "aarch64-unknown-linux-gnu",
                "-C",
                f"linker={linker.resolve()}",
            ]
        )
    subprocess.run(cmd, cwd=HERE, input=code().encode(), check=True)


def seeds(panel, root, task, index):
    prefix = f"retention/{root}/{panel}/{task}/{index}/"
    return tuple(
        int.from_bytes(
            hashlib.sha256((prefix + role).encode("ascii")).digest()[:8], "little"
        )
        for role in ("replay", "initial", "mask", "switch", "local")
    )


def roots():
    path = HERE / "seeds.tsv"
    require(
        (HERE / "commitment.sha256").read_text() == manifest(HERE, ("seeds.tsv",)),
        "seed commitment",
    )
    pairs = [row.split("\t") for row in path.read_text().splitlines()]
    require(
        tuple(p for p, _ in pairs) == tuple(PANELS) and len({r for _, r in pairs}) == 4,
        "seed roles",
    )
    seen = set()
    for panel, root in m.roots().items():
        for _, _, p in m.jobs(panel, root):
            seen.update(m.HEAD.unpack(p)[1:5])
    for panel, root in pairs:
        require(len(root) == 32 and len(bytes.fromhex(root)) == 16, "seed length")
        for task, i in itertools.product(m.TASKS, range(PANELS[panel])):
            for seed in seeds(panel, root, task, i):
                require(seed not in seen, "stream collision")
                seen.add(seed)
    return dict(pairs)


def choice(selected, key, mode, name):
    if name == "U":
        return 8, selected[*key, "both", "A"][1]
    return selected[*key, mode if name == "K" else "both", name]


def requests(panel, task, selected):
    schedule = {}
    for mode, v in itertools.product(MODES, m.MASKS):
        if panel == "development":
            ids = range(10)
        else:
            ids = sorted(
                {
                    choice(selected, (task, v, t), mode, name)[0]
                    for t, name in itertools.product(m.BUDGETS, FORECASTS)
                }
            )
        schedule[mode, v] = tuple(ids)
    return schedule


def jobs(panel, root, selected):
    for task in m.TASKS:
        schedule = requests(panel, task, selected)
        mask = bytes(i in ids for ids in schedule.values() for i in range(10))
        for index in range(PANELS[panel]):
            streams = seeds(panel, root, task, index)
            packet = m.struct.pack(
                "<4s5QB60s", b"RTN1", *streams, m.TASKS.index(task), mask
            )
            yield task, index, streams, schedule, packet


def tune(values):
    from statistics import fmean

    selected = {}
    rows = [(*KEY, "mode", "control", "memory", "readout", "return")]
    for key in m.KEYS:
        for name, arms in FORECASTS.items():
            for mode in MODES if name == "K" else ("both",):
                means = {}
                for i, a in itertools.product(arms, range(8)):
                    modes = MODES[:2] if mode == "both" else (mode,)
                    samples = [values[*key, s, i, a] for s in modes]
                    require(
                        all(len(x) == PANELS["development"] for x in samples),
                        "incomplete tuning",
                    )
                    means[i, a] = fmean(map(fmean, samples))
                best = max(means.values())
                winner = min(x for x, v in means.items() if best - v <= EPS)
                selected[*key, mode, name] = winner
                i, a = winner
                rows.append((*key, mode, name, m.ARMS[i], m.READOUTS[a], means[winner]))
    return selected, text(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--lint", action="store_true")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--arm-linker", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe = args.worker or Path(tmp) / "worker"
        compile_worker(exe, args.test, args.lint, args.arm_linker)
        if args.test:
            subprocess.run([exe, "--test-threads=1"], check=True)
