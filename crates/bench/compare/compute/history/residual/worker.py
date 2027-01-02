"""Capture endpoint scores, actions, and transition statistics from the frozen learner."""

import argparse
import csv
import hashlib
import itertools
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(1, str(BASE / "retention"))
import program as p
from program import MODES, digest, m, manifest, require

HEAD = struct.Struct("<4s5QB60s24s")
PANELS = {"tune": 32, "screen": 64}
ROLES = ("replay", "initial", "mask", "switch", "local")
INPUTS = (
    *m.SOURCES[:12],
    "memory/memory.py",
    "memory/screen.rs",
    "memory/window.rs",
    "memory/seeds.tsv",
    "memory/commitment.sha256",
    "retention/program.py",
    "retention/worker.rs",
    "retention/selected.tsv",
    "retention/seeds.tsv",
    "retention/commitment.sha256",
    *(
        f"residual/{x}"
        for x in (
            "protocol.md",
            "seeds.tsv",
            "commitment.sha256",
            "moments.rs",
            "tests.rs",
            "worker.py",
            "correction.py",
            "panel.py",
            "review.py",
            "run.py",
            "test_residual.py",
        )
    ),
)
FILES = ("tune.gz", "screen.gz", "selected.tsv", "workflow.json")


def check_source():
    path = HERE / "source.sha256"
    require(path.read_text() == manifest(BASE, INPUTS), "source mismatch")
    return digest(path)


def compile_worker(exe, lint=False, tests=False):
    rust = p.code()
    for old, new in (
        ("clocks: Vec<u64>,", "clocks: Vec<u64>, values:Vec<[[f32;3];TRAIN]>,"),
        ("for row in q {", "self.values.push(q);for row in q {"),
        ("[0; 105]", "[0; 129]"),
        ('b"RTN1"', 'b"RSD1"'),
        (
            "let mut fits = requested.as_chunks",
            "let mut picks=requested[60..].as_chunks::<4>().0.iter();let mut fits = requested[..60].as_chunks",
        ),
        (
            "assert_eq!(&selected[7..], &[1, 1, 1]);",
            """assert_eq!(selected[9],1);self.moments(&batches);let pick=picks.next().unwrap();
                    assert!(selected.iter().all(|&x|x<=1));
                    assert!(pick.as_chunks::<2>().0.iter().all(|v|selected[usize::from(v[0])]==1));""",
        ),
        (
            "self.fit(&batches, init, visible, id, mark);",
            "self.values.clear();self.fit(&batches, init, visible, id, mark);self.emit_values(id,pick);",
        ),
    ):
        rust = m.build.once(rust, old, new)
    rust += (HERE / "moments.rs").read_text()
    flags = [
        "clippy-driver" if lint else "rustc",
        *p.FLAGS,
        *(["--test"] if tests else []),
        "--crate-name",
        "residual",
        "-",
        "-o",
        exe.resolve(),
    ]
    subprocess.run(flags, cwd=HERE, check=True, input=rust.encode())


def fixed():
    with (BASE / "retention/selected.tsv").open() as f:
        result = {
            (
                r["task"],
                int(r["visible"]),
                int(r["updates"]),
                r["mode"],
                r["control"],
            ): (m.ARMS.index(r["memory"]), m.READOUTS.index(r["readout"]))
            for r in csv.DictReader(f, delimiter="\t")
        }
    require(len(result) == 56, "fixed choices")
    return result


def seeds(root, panel, task, index):
    key = f"residual/{root}/{panel}/{task}/{index}/"
    return tuple(
        int.from_bytes(hashlib.sha256((key + role).encode()).digest()[:8], "little")
        for role in ROLES
    )


def roots():
    require(
        (HERE / "commitment.sha256").read_text() == manifest(HERE, ("seeds.tsv",)),
        "seed commitment",
    )
    pairs = [line.split("\t") for line in (HERE / "seeds.tsv").read_text().splitlines()]
    require(
        [k for k, _ in pairs] == list(PANELS) and len({v for _, v in pairs}) == 2,
        "seed panels",
    )
    seen = set()
    for k, v in p.roots().items():
        for task, i in itertools.product(m.TASKS, range(p.PANELS[k])):
            seen.update(p.seeds(k, v, task, i))
    for k, v in pairs:
        require(len(bytes.fromhex(v)) == 16, "seed length")
        for task, i in itertools.product(m.TASKS, range(PANELS[k])):
            for seed in seeds(v, k, task, i):
                require(seed not in seen, "stream collision")
                seen.add(seed)
    return dict(pairs)


def jobs(panel, root, controls):
    for task, i in itertools.product(m.TASKS, range(PANELS[panel])):
        schedule = {}
        picks = []
        for s, v in itertools.product(MODES, m.MASKS):
            ids = set()
            for t in m.BUDGETS:
                key = task, v, t
                picks.extend(p.choice(controls, key, s, "F"))
                ids.update(p.choice(controls, key, s, k)[0] for k in ("F", "A", "K"))
            schedule[s, v] = sorted(ids)
        streams = seeds(root, panel, task, i)
        flags = bytes(k in ids for ids in schedule.values() for k in range(10))
        yield (
            task,
            i,
            streams,
            schedule,
            HEAD.pack(b"RSD1", *streams, m.TASKS.index(task), flags, bytes(picks)),
        )


def clock(packet):
    return struct.Struct(f"<{12 + 32 * sum(packet[45:105])}Q")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--lint", action="store_true")
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "test"
        compile_worker(exe, opts.lint, opts.test)
        if opts.test:
            subprocess.run([exe, "--test-threads=1"], check=True)
