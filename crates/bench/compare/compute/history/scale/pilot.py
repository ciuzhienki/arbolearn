"""Run the exploratory gates with independent data before the formal study."""

import argparse
import gzip
import hashlib
import itertools
import math
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
PILOT = {
    "fitting": "f08f005d51af99410dffb46c69c69f48",
    "screening": "c7aa6b6925f11b50e81a29d0639ad093",
}
GROUPS = {"F": range(45), "E": range(45, 54), "M": range(54, 63)}
BUDGETS = (140, 280)
FAMILIES = ("ramp", "load")
FLAGS = [
    "--edition",
    "2024",
    "-Dwarnings",
    "-C",
    "opt-level=3",
    "-C",
    "codegen-units=1",
]
ROW = struct.Struct("<4d2B")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text(rows):
    def fmt(v):
        return f"{v:.12f}" if isinstance(v, float) else str(v)

    return "".join("\t".join(map(fmt, row)) + "\n" for row in rows)


def streams(name, root, n):
    for i, family in itertools.product(range(n), FAMILIES):
        prefix = f"scale/{root}/{name}/{family}/{i}/"
        seeds = tuple(
            int.from_bytes(hashlib.sha256((prefix + r).encode()).digest()[:8], "little")
            for r in ("law", "replay", "order")
        )
        yield family, i, seeds


class Summary(NamedTuple):
    value: float
    outside: float
    smooth: float
    rate: float
    outer_rate: float
    smooth_rate: float


def summarize(cases):
    return Summary(
        *(fmean(v[j] for v in cases) for j in range(3)),
        *(fmean(v[j] >= 0.10 for v in cases) for j in range(3, 6)),
    )


def guards(candidate, reference):
    return all(candidate[j] - reference[j] >= -0.0005 for j in range(3)) and all(
        candidate[j] - reference[j] <= 0.01 for j in (4, 5)
    )


def choice(records, group):
    legal = [i for i in GROUPS[group] if guards(records[i], records[0])]
    best = min(
        legal or GROUPS[group], key=lambda i: (records[i].rate, -records[i].value, i)
    )
    return best, bool(legal)


def parse(body, name, root):
    n = 63 if name == "fitting" else 4
    data = {(b, k): [] for b in BUDGETS for k in range(n)}
    offset = 0
    for _, _, seeds in streams(name, root, 256):
        require(
            body[offset : offset + 28] == struct.pack("<4s3Q", b"SCL0", *seeds),
            "header",
        )
        offset += 28
        rows = []
        for _ in range(4 * n):
            item = ROW.unpack_from(body, offset)
            require(
                all(map(math.isfinite, item))
                and min(item[1], item[3]) >= -1e-10
                and max(item[4:]) < 42,
                "score",
            )
            offset += ROW.size
            rows.append(item)
        for j, b in enumerate(BUDGETS):
            for k in range(n):
                r = rows[j * n + k]
                q = rows[(2 + j) * n + k]
                require(q[:2] == q[2:4], "null support")
                data[b, k].append((r[0], r[2], q[0], r[1], r[3], q[1]))
    require(offset == len(body), "trailing results")
    return {b: [summarize(data[b, i]) for i in range(n)] for b in BUDGETS}


def run(folder, exe, name, indices):
    root = PILOT[name]
    seeds = text(s for _, _, s in streams(name, root, 256)).encode()
    start = time.perf_counter()
    trial = subprocess.run(
        [exe, *map(str, indices)], input=seeds, stdout=subprocess.PIPE, check=True
    )
    elapsed = time.perf_counter() - start
    body = trial.stdout
    print(
        f"{name} in {elapsed:.2f}s, payload {hashlib.sha256(body).hexdigest()}",
        flush=True,
    )
    with (folder / f"{name}.bin.gz").open("xb") as f:
        f.write(gzip.compress(body, compresslevel=2, mtime=0))
    return parse(body, name, root)


def screen(folder):
    folder.mkdir(parents=True, exist_ok=False)
    seen = [
        x
        for name, root in PILOT.items()
        for _, _, seeds in streams(name, root, 256)
        for x in seeds
    ]
    require(len(seen) == len(set(seen)), "repeated stream")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        exe = Path(tmp) / "pilot"
        subprocess.run(["rustc", *FLAGS, "pilot.rs", "-o", exe], cwd=HERE, check=True)
        fit = run(folder, exe, "fitting", [])
        selection = {(b, g): choice(fit[b], g) for b in BUDGETS for g in GROUPS}
        indices = [v[0] for v in selection.values()]
        (folder / "indices.tsv").write_text(text([indices]))
        test = run(folder, exe, "screening", indices)
    controls = [("sweeps", "candidate", *Summary._fields, "eligible")]
    rows = [
        ("sweeps", "class", "candidate", "fit_pass", "screen_pass", *Summary._fields)
    ]
    for b in BUDGETS:
        for i, v in enumerate(fit[b]):
            controls.append((b, i, *v, int(guards(v, fit[b][0]))))
        ref = test[b][0]
        rows.append((b, "B", 0, "", "", *ref))
        for j, group in enumerate(GROUPS, 1):
            idx, eligible = selection[b, group]
            v = test[b][j]
            passed = eligible and guards(v, ref) and ref.rate - v.rate >= 0.01
            rows.append((b, group, idx, int(eligible), int(passed), *v))
    (folder / "fitting.tsv").write_text(text(controls))
    (folder / "screen.tsv").write_text(text(rows))
    print(text(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    screen(parser.parse_args().records.resolve())
