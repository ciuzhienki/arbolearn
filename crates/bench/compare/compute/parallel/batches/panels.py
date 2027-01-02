"""Fixed cases, build identities and memory estimates for the public screen."""

import hashlib
import itertools
import json
import tempfile
from pathlib import Path
from typing import NamedTuple

import build

HERE = Path(__file__).resolve().parent
LOCK = HERE / "freeze.json"
CPU = ("pack3", "pack1", "full", "points")
DIRECT = ("full", "points")
THREE = ("pack3", "sep64", "joint64", "sep32", "joint32")
METHODS = (*THREE, "pack1", "max64", "max32", *DIRECT)
GPU = tuple(m for m in METHODS if m not in CPU)
KEYS = ("5e8a8429934ac6d1", "bd10a4f01e3c6857")
DEV = "135724681234abcd"
PRIMARY = ((64, 257, 8), (1024, 65, 8))
GIB = 1 << 30
LIMIT = 900
TIMEOUT = 120


class Job(NamedTuple):
    key: str
    n: int
    w: int
    h: int
    variant: str
    method: str

    @property
    def roles(self):
        return ("prior", "max", "forward") if self.method in THREE else ("max",)

    def command(self):
        return [
            self.method,
            self.key,
            str(self.n),
            str(self.w),
            str(self.h),
            self.variant,
        ]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def load(path):
    return json.loads(path.read_text())


def arrays(s, a, e, n, b=8, count=3):
    i = 4 * (s + a + e + 2) + b * (3 * s + 2 * a + 3 * e)
    o = 24 * s + b * (3 * s + 6 * a)
    return i, o, (b + 8) * count * n


def ceiling(n, w, h):
    s = n + 64 * (h - 1) + 1
    a = n * w + 576 * (h - 1)
    e = 2 * a
    i, o, r = arrays(s, a, e, n)
    return GIB + 64 * s + 40 * a + 64 * e + i + 6 * o + 2 * r, GIB + i + o + r


def fits(n, w, h):
    host, device = ceiling(n, w, h)
    return host < 2 * GIB and device < 3 * GIB


def cases():
    base = itertools.product((1, 64, 1024, 4096), (65, 257), (1, 8))
    items = [(*shape, "base") for shape in base]
    items.extend((*t, v) for t in PRIMARY for v in ("shift", "mirror", "split"))
    accepted = []
    for n, w, h, v in items:
        while n and not fits(n, w, h):
            n //= 2
        if n and (n, w, h, v) not in accepted:
            accepted.append((n, w, h, v))
    return accepted


def jobs():
    result = [Job(DEV, 7, 65, 3, "base", method) for method in GPU]
    panels = cases()
    ordered = []
    for j, case in enumerate(panels):
        pivot = j % len(METHODS)
        ordered.extend((*case, m) for m in METHODS[pivot:] + METHODS[:pivot])
    quartet = []
    for anchor in PRIMARY:
        group = [
            (*anchor, v, m)
            for v, m in (
                ("base", "sep64"),
                ("base", "joint64"),
                ("split", "joint64"),
                ("split", "sep64"),
            )
        ]
        if all(item in ordered for item in group):
            quartet.extend(group)
    rest = [row for row in ordered if row not in quartet]
    for group in (quartet, rest):
        result.extend(Job(KEYS[0], *row) for row in group)
        result.extend(Job(KEYS[1], *row) for row in reversed(group))
    return result


def sources():
    files = [
        *[f"{stem}.rs" for stem in build.FILES],
        "test_model.rs",
        "examples.rs",
        "prior_check.py",
        "protocol.md",
        "build.py",
        "panels.py",
        "capture.py",
        "decode.py",
        "review.py",
        "results.py",
        "test_screen.py",
        "../factor/packed.rs",
        "../factor/reference.py",
        "../factor/verify.py",
        "../factor/fixtures.py",
        "../factor/generate.py",
        "../levels/build.py",
        "../levels/worker.rs",
        "../levels/tests.rs",
        "../levels/device.rs",
        "../levels/view.rs",
        "../levels/image.rs",
        "../levels/kernel.rs",
        "../levels/simulate.rs",
        "../levels/terms/build.py",
        "../levels/terms/device.rs",
        "../levels/terms/host.rs",
        "../levels/terms/tests.rs",
    ]
    return {
        str((HERE / f).resolve().relative_to(HERE.parent)): sha(HERE / f) for f in files
    }


def identity(work):
    info = load(work / "build.json")
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        src = build.stage(Path(tmp))
        expected = {f.name: sha(f) for f in src.glob("*.rs")}
    require(info["inputs"] == expected, "staged sources differ")
    require(
        info["response"] and sha(work / "worker") == info["worker"],
        "CUDA executable identity",
    )
    return {
        "build": info,
        "sources": sources(),
        "plan": hashlib.sha256(dump(jobs()).encode()).hexdigest(),
        "processes": len(jobs()),
    }
