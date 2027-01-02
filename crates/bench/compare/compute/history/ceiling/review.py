"""Compare fixed planners with the best single average in each recorded fit."""

import argparse
import csv
import gzip
import hashlib
import math
import struct
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
PHASE = HERE.parent / "phase"
TASKS = ("recovery", "throughput")
HEAD = struct.Struct("<4s11Q")
ROW = struct.Struct("<dH")
EPS = 1e-10


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(name):
    with (PHASE / name).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def choose(values, preferred=0):
    best = max(values)
    return next(i for i in (preferred, *range(len(values))) if best - values[i] <= EPS)


def solve(model, policy=None):
    """Back up six starts at one coordinate, with the last stage terminal."""
    v = [0.0] * 8
    actions = bytearray(6)
    for i in reversed(range(6)):
        j = i // 2 * 2 + 2
        low, high = v[j], v[j + 1]
        options = range(3) if policy is None else (policy[i],)
        v[i] = -math.inf
        for a in options:
            r, p = model[3 * i + a]
            value = r + 0.95 * (low + p * (high - low))
            if value > v[i]:
                v[i], actions[i] = value, a
    return sum(v), bytes(actions)


@cache
def exact(task, x, policy):
    model = []
    for i in range(18):
        t, s, a = i // 6, i // 3 % 2, i % 3
        if task == "recovery":
            p = 1 - (1 - (0.50 + 0.35 * s) / (1 + 2 * x * x)) * 0.6**a
            r = p - 0.18 * a
        else:
            p = (0.6 + 0.3 * s) / (1 + x) ** a
            r = 0.16 * a - 0.06 * (a == 2) + 0.20 * s - (1 - p) * (0.25 + 0.25 * t)
        model.append((r, p))
    return solve(model, policy)[0]


def evaluate(task, xs, policy):
    return math.fsum(
        exact(task, x, policy[6 * j : 6 * j + 6]) for j, x in enumerate(xs)
    ) / len(policy)


def interpolate(samples, left):
    for j in range(16):
        weight = (2 * j + 1) / 32
        model = []
        for i in range(18 * left, 18 * left + 18):
            a, b = samples[i], samples[i + 18]
            model.append(tuple(x + weight * (y - x) for x, y in zip(a, b, strict=True)))
        yield model


def rank(samples, left, policies):
    estimates = [0.0] * len(policies)
    direct = bytearray()
    for j, model in enumerate(interpolate(samples, left)):
        direct.extend(solve(model)[1])
        for k, pi in enumerate(policies):
            estimates[k] += solve(model, pi[6 * j : 6 * j + 6])[0] / 96
    return choose(estimates[-7:]), choose(estimates, 14), bytes(direct)


def policies(stream, size):
    data = stream.read(size * 7)
    require(len(data) == size * 7 and max(data) < 3, "invalid policy block")
    stream.seek(7, 1)
    return [data[i : i + size] for i in range(0, len(data), size)]


def read_fit(stream, task, t, layout, audit, fixed):
    candidates = []
    for end in [3 * t // 4] * 3 + [t] * 3:
        require(struct.unpack("<9H", stream.read(18))[-1] == end, "grid endpoint")
        anchors = policies(stream, 30)
        candidates.extend(policies(stream, 96))
        if audit:
            # Skip model scores and parameters. The comparison uses stored actions and observations.
            stream.seek(7 * 288 * 4 + 9 * 227 * 8, 1)
    x = list(ROW.iter_unpack(stream.read(900)))
    stream.seek(900, 1)
    v = ROW.iter_unpack(stream.read(900))
    samples = [((r + s) / t, (a + b) / t) for (r, a), (s, b) in zip(x, v, strict=True)]
    require(
        len(samples) == 90
        and all(math.isfinite(r) and 0 <= p <= 1 for r, p in samples),
        "invalid observations",
    )
    h, _, reuse, _, _ = (i for i, *_ in struct.iter_unpack("<B7d", stream.read(285)))
    require(max(h, reuse, fixed) < 7, "invalid selection")
    local, quadratic = stream.read(96), stream.read(96)
    require(len(quadratic) == 96 and max(local + quadratic) < 3, "invalid table")

    support = (0, 0.25, 0.75, 0.875, 1) if layout % 2 else (0, 0.125, 0.25, 0.75, 1)
    ta, all_grids, direct = rank(samples, support.index(0.25), candidates[21:])
    privileged = choose([evaluate(task, support, pi) for pi in anchors])
    grid = [(17 + 2 * j) / 64 for j in range(16)]
    scores = [evaluate(task, grid, pi) for pi in candidates]
    return {
        "local": evaluate(task, grid, local),
        "quadratic": evaluate(task, grid, quadratic),
        "direct": evaluate(task, grid, direct),
        "model7": scores[35 + ta],
        "model21": scores[21 + all_grids],
        "anchors": scores[35 + privileged],
        "T7": max(scores[35:]),
        "T21": max(scores[21:]),
        "N21": max(scores[:21]),
        "K_TA": scores[35],
        "reuse": scores[35 + reuse],
        "S": scores[35 + h],
        "H": scores[h],
        "tuned_NR": scores[fixed],
    }


def read(records, fresh):
    compressed = {
        k: v
        for v, k in (
            s.split() for s in (PHASE / "records.sha256").read_text().splitlines()
        )
    }
    results = defaultdict(list)
    panels = rows("payload.tsv")[-2:]
    require([x["panel"] for x in panels] == ["a", "b"], "wrong panels")
    for panel in panels:
        name = panel["panel"]
        path = records / f"{name}.bin.gz"
        require(path.is_file() and not path.is_symlink(), "missing panel")
        if not fresh:
            require(
                hashlib.sha256(path.read_bytes()).hexdigest() == compressed[path.name],
                "archive mismatch",
            )
        with gzip.open(path) as f:
            require(
                hashlib.file_digest(f, "sha256").hexdigest() == panel["payload_sha256"],
                "panel mismatch",
            )
            f.rewind()
            for i, task in enumerate(TASKS):
                for j in range(1024):
                    header = HEAD.unpack(f.read(HEAD.size))
                    require(
                        header[0] == b"PHS\x01" and header[5:8] == (i, 1, int(j == 0)),
                        "wrong fit",
                    )
                    for k, t in enumerate((336, 672)):
                        fixed, ta = header[8 + 2 * k : 10 + 2 * k]
                        require(ta == 0, "unexpected full fixed choice")
                        results[task, t].append(
                            read_fit(f, task, t, header[4], j == 0, fixed)
                        )
            require(not f.read(1), "extra fit")
    return results


def summary(results):
    previous = {
        (x["task"], int(x["budget"]), x["method"]): float(x["return"])
        for x in rows("matrix.tsv")
    }
    out = [
        "task budget method reference mean difference a b declines worst le_neg025 le_neg005 le_zero le_pos005 le_pos025".replace(
            " ", "\t"
        )
    ]
    for (task, t), batch in results.items():
        require(len(batch) == 2048, "panel count")
        for method in batch[0]:
            values = [r[method] for r in batch]
            mean = fmean(values)
            if method in ("local", "quadratic", "K_TA", "reuse", "S", "H", "tuned_NR"):
                require(
                    abs(mean - previous[task, t, method]) < 5.01e-11,
                    "phase mean mismatch",
                )
            refs = ["T21"]
            if method == "model7":
                refs.extend(("reuse", "anchors"))
            if method == "direct":
                refs.extend(("model7", "model21"))
            for ref in refs:
                d = [r[method] - r[ref] for r in batch]
                continuous = [mean, fmean(d), fmean(d[:1024]), fmean(d[1024:])]
                counts = [
                    sum(x <= limit + EPS for x in d)
                    for limit in (-0.025, -0.005, 0, 0.005, 0.025)
                ]
                fields = [
                    task,
                    t,
                    method,
                    ref,
                    *(f"{x:.10f}" for x in continuous),
                    sum(x < -EPS for x in d),
                    f"{min(d):.10f}",
                    *counts,
                ]
                out.append("\t".join(map(str, fields)))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    require(
        summary(read(args.records, args.fresh)) == (HERE / "ceiling.tsv").read_text(),
        "summary mismatch",
    )
    print("Verified both phase policy payloads and all ceiling comparisons.")
