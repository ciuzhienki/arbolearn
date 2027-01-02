"""Compare continuing learners. Only reconstructing the raw archive needs NumPy."""

import json
import math
import re
import struct
import sys
from pathlib import Path
from statistics import fmean, median, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review
from control_metrics import ATOL, RTOL
from review import CASES, DIGEST, STEPS, finite, line, pack, require, sha, sizes, table
from run import JAX as STUDY
from run import PEER

MODES = STUDY.modes
FIELDS = ("losses", "weights", "moments", "scores")


def align(values, shape):
    """Burn records by shape, then slot. JAX flattens each slot by layer."""
    _, d, h, c = shape
    layers = [(d, h), (h,), (h, c), (c,)]
    require(len(set(layers)) == len(layers), "ambiguous parameter shapes")
    slots = {}
    start = 0
    for dims in sorted(layers):
        for moment in (1, 2):
            end = start + math.prod(dims)
            slots[dims, moment] = values[start:end]
            start = end
    require(start == len(values), "incorrect moment length")
    return [v for m in (1, 2) for dims in layers for v in slots[dims, m]]


def delta(a, b, n):
    # Both processes export f32, often with different decimal formatting.
    raw = [pack(v, n) for v in (a, b)]
    left, right = (struct.unpack(f"<{n}f", v) for v in raw)
    errors = [abs(x - y) for x, y in zip(left, right, strict=True)]
    indices = [i for i, e in enumerate(errors) if e > ATOL + RTOL * abs(right[i])]
    first = None
    if indices:
        i = indices[0]
        first = [i, left[i], right[i]]
    return {
        "digests": list(map(sha, raw)),
        "first": first,
        "failed": len(indices),
        "max_abs": max(errors),
    }


def training_set(root, order):
    from _fixture import fixture

    case, seed = order["case"], order["seed"]
    fixture_file = root / f"{case}-{seed}-fixture.json"
    data = json.loads(fixture_file.read_bytes())
    fingerprint, arrays = fixture(data)
    spec = data["spec"]
    require(
        spec["objective"] == case.split("-")[0]
        and spec["shape"] == CASES[case]
        and spec["group"] is True
        and spec["seed"] == seed,
        "wrong fixture",
    )
    return fingerprint, spec, arrays


def metrics(case, spec, arrays, losses, checkpoints, modes):
    from _review import initial_loss, score

    target = initial_loss(spec, arrays)
    for v in losses:
        require(
            len(v) == STEPS[-1] and abs(v[0] - target) <= ATOL + RTOL * abs(target),
            "unexpected prefix",
        )
    rows = []
    previous = 0
    for step, a, b in zip(STEPS, *checkpoints, strict=True):
        row = {"step": step, "quality": []}
        for worker, mode in zip((a, b), modes, strict=True):
            clock = worker["clock"]
            timed = step < 1090 and mode != "ordinary"
            require(
                type(worker["step"]) is int
                and worker["step"] == step
                and (type(clock) is int and clock == step if timed else clock is None),
                "incorrect snapshot or clock",
            )
            scores = arrays[4].copy()
            scores.flat[:] = worker["scores"]
            name = "mae" if spec["objective"] == "mse" else "accuracy"
            observed = score(scores, arrays[4], spec["objective"])[name]
            require(
                abs(observed - worker["quality"]) < 1e-12, "different held-out measure"
            )
            row["quality"].append(worker["quality"])
        row["losses"] = delta(*(v[previous:step] for v in losses), step - previous)
        for field, n in sizes(case).items():
            values = [worker[field] for worker in (a, b)]
            if field == "moments":
                values = [
                    align(v, spec["shape"]) if m in ("window", "ordinary") else v
                    for m, v in zip(modes, values, strict=True)
                ]
            row[field] = delta(*values, n)
        rows.append(row)
        previous = step
    return rows


def compact(root, order):
    fingerprint, spec, arrays = training_set(root, order)
    pair, losses, checkpoints = review.read_pair(root, order, MODES)
    info = pair["jax"].pop("jax")
    require(info.pop("fixture") == fingerprint, "JAX read different inputs")
    pair["fixture"] = fingerprint
    pair["checks"] = metrics(order["case"], spec, arrays, losses, checkpoints, MODES)
    return info, pair


def source(root):
    meta, orders, versions = review.collection(root, STUDY)
    peer = (root / "peer.sha256").read_text().split()
    require(
        len(peer) == 2 and peer[1] == PEER.name and re.fullmatch(DIGEST, peer[0]),
        "invalid peer digest",
    )
    meta["peer"] = peer[0]
    rows = []
    for order in orders:
        info, pair = compact(root, order)
        require(meta.setdefault("jax", info) == info, "mixed workers")
        rows.append(line(pair))
    return line(meta) + b"".join(rows), versions


def validate(diff, n):
    require(
        len(diff["digests"]) == 2
        and all(re.fullmatch(DIGEST, x) for x in diff["digests"]),
        "invalid digests",
    )
    count, maximum = diff["failed"], diff["max_abs"]
    first = diff["first"]
    require(
        type(count) is int and 0 <= count <= n and finite(maximum) and maximum >= 0,
        "invalid error count",
    )
    if count:
        i, x, y = first
        require(
            type(i) is int
            and 0 <= i < n
            and finite(x)
            and finite(y)
            and ATOL + RTOL * abs(y) < abs(x - y) <= maximum
            and diff["digests"][0] != diff["digests"][1],
            "invalid witness",
        )
    else:
        require(
            first is None
            and (diff["digests"][0] != diff["digests"][1] or maximum == 0),
            "inconsistent agreement",
        )


def check_pair(pair):
    case = pair["trial"]["case"]
    review.check_run(pair["window"])
    review.check_run(pair["jax"], jax=True)
    annotate(case, pair["checks"])


def annotate(case, checks):
    previous = 0
    failed = set()
    for step, row in zip(STEPS, checks, strict=True):
        require(step == row["step"] and len(row["quality"]) == 2, "wrong horizon")
        for q in row["quality"]:
            require(
                finite(q)
                and q >= 0
                and (case == "mse-wide" or (q <= 1 and q * 512 == int(q * 512))),
                "invalid score",
            )
        for field, n in {"losses": step - previous, **sizes(case)}.items():
            validate(row[field], n)
            if row[field]["failed"]:
                failed.add(field)
        row["passed"] = set(FIELDS) - failed
        previous = step


def restore(data, versions):
    meta, *pairs = map(json.loads, data.splitlines())
    orders = [p["trial"] for p in pairs]
    review.schedule(orders, STUDY)
    require(
        versions.isascii()
        and not re.search(rb"[/@\\]", data + versions)
        and all(
            t in versions
            for t in (
                b"NVIDIA A16",
                b"rustc 1.100.1",
                b"burn 0.22.1",
                b"profile-rolling,cube-blas",
            )
        )
        and meta["protocol"] == review.protocol(STUDY)
        and meta["versions"] == sha(versions)
        and meta["orders"] == sha(b"".join(map(line, orders)))
        and all(re.fullmatch(DIGEST, meta[k]) for k in ("worker", "peer")),
        "invalid provenance",
    )
    info = meta["jax"]
    require(
        info["device"] == "NVIDIA A16"
        and info["backend"] == "gpu"
        and info["accelerator"] == [versions.decode().splitlines()[0]]
        and info["boundary"] == "group"
        and info["precision"] == "highest"
        and info["checked_gradients"] is info["jit"] is True
        and info["powi"] is info["x64"] is False
        and info["jax"] == info["jaxlib"] == "0.12.2",
        "invalid JAX settings",
    )
    digests = {p["fixture"] for p in pairs}
    require(
        len(digests) == len(pairs) and all(re.fullmatch(DIGEST, d) for d in digests),
        "different fixtures required",
    )
    cases = {case: [] for case in CASES}
    for pair in pairs:
        check_pair(pair)
        cases[pair["trial"]["case"]].append(pair)
    return cases


def comparisons(cases):
    for case, trials in cases.items():
        for i, step in enumerate(STEPS):
            checks = [t["checks"][i] for t in trials]
            values = [v["quality"] for v in checks]
            quality = " / ".join(
                f"{fmean(col):.6f}" for col in zip(*values, strict=True)
            )
            changes = [a - b for a, b in values]
            yield [
                case,
                step,
                *(sum(k in v["passed"] for v in checks) for k in FIELDS),
                sum(len(v["passed"]) == len(FIELDS) for v in checks),
                quality,
                f"{fmean(changes):+.6f} ± {stdev(changes) / math.sqrt(len(changes)):.6f}",
            ]


def errors(cases):
    for case, trials in cases.items():
        for field in FIELDS:
            failed = []
            maximum = 0
            for t in trials:
                previous = 0
                for row in t["checks"]:
                    diff = row[field]
                    maximum = max(maximum, diff["max_abs"])
                    if diff["first"]:
                        index, x, y = diff["first"]
                        step = (
                            previous + index + 1 if field == "losses" else row["step"]
                        )
                        failed.append((step, t["trial"]["seed"], x, y))
                    previous = row["step"]
            step, seed, x, y = min(failed) if failed else ("-", "-", 0, 0)
            witness = f"{x:.7g} / {y:.7g}" if failed else "-"
            yield [case, field, step, seed, witness, f"{maximum:.5g}"]


def measurements(cases):
    def process(key, divisor, decimals):
        def summary(m):
            values = [t[m][key] for t in trials]
            if None in values:
                return "missing"
            result = max(values) if key == "gpu_mib" else median(values)
            return f"{result / divisor:.{decimals}f}"

        return review.both(summary, MODES)

    for case, trials in cases.items():
        passed = all(len(t["checks"][-1]["passed"]) == len(FIELDS) for t in trials)
        # Operational diagnostics remain visible for failed trajectories.
        times = review.timing(trials, CASES[case][0], MODES)
        if not passed:
            times[3:] = ["-"] * 3
        yield [
            case,
            *times,
            process("setup_ns", 1e6, 2),
            process("peak_kib", 1024, 1),
            process("gpu_mib", 1, 0),
        ]


def report(data, versions):
    cases = restore(data, versions)
    yield from table(
        "Case,Step,Losses,Weights,Moments,Scores,All,Quality,Change ± SE",
        comparisons(cases),
    )
    yield ""
    yield from table("Case,Field,First Step,Seed,First Pair,Max Error", errors(cases))
    yield ""
    yield from table(
        "Case,P50,P95,Rows per Second,Paired P50,Paired P95,Lower Counts,Setup,Peak RSS,Device Sample",
        measurements(cases),
    )


if __name__ == "__main__":
    review.archive(review.arguments(__doc__), STUDY, source, report)
