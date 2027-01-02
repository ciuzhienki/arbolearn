"""Audit paired Adam publications and reproduce the tables with the standard library."""

import argparse
import gzip
import json
import math
import re
import struct
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from run import PUBLICATION, choices

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parents[4] / "training/supervised"),
    str(HERE.parents[7] / "device/bench"),
]

from _regression.paired import compare_blocks, valid_block
from _timing import p95
from controls.review import CASES, require, sha, table

MODES = PUBLICATION.modes
STEPS = (33, 129, 1089, 1090)
DIGEST = r"[a-f0-9]{64}"
F32 = struct.Struct("<f")
ARCHIVE = "runs.jsonl.gz"


def line(record):
    return (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()


def protocol(study=PUBLICATION):
    path = study.protocol
    digest = sha(path.read_bytes())
    require(
        path.with_suffix(".sha256").read_text().split() == [digest, path.name],
        "changed protocol",
    )
    return digest


def schedule(orders, study=PUBLICATION):
    require(len(orders) == 36, "incomplete panel")
    positions = Counter()
    for i, row in enumerate(orders):
        case, seed, order = row["case"], row["seed"], row["order"]
        require(
            row.keys() == {"case", "seed", "order"}
            and case in CASES
            and type(seed) is int
            and seed == study.seed + i // 3
            and order in (list(study.modes), list(reversed(study.modes))),
            "unexpected trial",
        )
        positions[case, order[0]] += 1
    require(
        len({(r["case"], r["seed"]) for r in orders}) == 36
        and all(positions[c, first] == 6 for c in CASES for first in study.modes),
        "duplicate or unbalanced orders",
    )


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def pack(values, size):
    require(
        isinstance(values, list) and len(values) == size and all(map(finite, values)),
        "invalid array",
    )
    try:
        return struct.pack(f"<{size}f", *values)
    except OverflowError as error:
        raise ValueError("outside f32 range") from error


def compare(values, size, modes=MODES):
    """Keep both bit digests. Retain a witness even for a signed zero change."""
    a, b = (pack(v, size) for v in values)
    left, right = modes
    result = {"length": size, left: sha(a), right: sha(b)}
    if a != b:
        indices = [
            i
            for i, (x, y) in enumerate(
                zip(memoryview(a).cast("I"), memoryview(b).cast("I"), strict=True)
            )
            if x != y
        ]
        first = indices[0]
        x, y = (F32.unpack_from(v, 4 * first)[0] for v in (a, b))
        result["difference"] = {
            "index": first,
            left: x,
            right: y,
            "count": len(indices),
            "max_abs": max(
                abs(x - y)
                for x, y in zip(
                    struct.unpack(f"<{size}f", a),
                    struct.unpack(f"<{size}f", b),
                    strict=True,
                )
            ),
        }
    return result


def sizes(case):
    _, d, h, c = CASES[case]
    n = (d + 1) * h + (h + 1) * c
    return {"weights": n, "moments": 2 * n, "scores": 512 * c}


def read_pair(root, order, modes):
    case, seed = order["case"], order["seed"]
    pair = {"trial": order}
    checks, losses = [], []
    for mode in modes:
        key = root / f"{case}-{seed}-{mode}"
        data = key.with_suffix(".json").read_bytes()
        row = json.loads(data)
        require(
            row.pop("case") == case
            and type(row["seed"]) is int
            and row.pop("seed") == seed
            and row.pop("mode") == mode
            and all(type(n) is int for n in row["shape"])
            and row.pop("shape") == CASES[case]
            and row.pop("rate") == 0.004,
            f"unexpected worker identity or workload in {key.name}",
        )
        values = row.pop("losses")
        require(all(finite(v) and v >= 0 for v in values), "invalid losses")
        losses.append(values)
        checks.append(row.pop("checks"))
        pair[mode] = row | {"sha256": sha(data), "exit": 0}
    return pair, losses, checks


def compact(root, order, modes=MODES):
    pair, losses, checks = read_pair(root, order, modes)
    pair["losses"] = compare(losses, STEPS[-1], modes)
    pair["checks"] = []
    for step, a, b in zip(STEPS, *checks, strict=True):
        require(a["step"] == b["step"] == step, "wrong checkpoint order")
        entry = {
            "step": step,
            "clock": [a["clock"], b["clock"]],
            "quality": [a["quality"], b["quality"]],
        }
        for label, size in sizes(order["case"]).items():
            entry[label] = compare([a[label], b[label]], size, modes)
        pair["checks"].append(entry)
    return pair


def collection(root, study=PUBLICATION):
    modes = study.modes
    expected = protocol(study)
    require(
        (root / "protocol.sha256").read_text().split()
        in ([expected, study.protocol.name], [expected, "protocol.md"]),
        "different collection protocol",
    )
    worker = (root / "worker.sha256").read_text()
    require(re.fullmatch(DIGEST + r"  worker\n", worker), "invalid worker manifest")
    orders = list(map(json.loads, (root / "orders.jsonl").read_bytes().splitlines()))
    schedule(orders, study)
    names = {f"{r['case']}-{r['seed']}-{m}" for r in orders for m in modes}
    for path in root.glob("*.exit"):
        code = path.read_bytes()
        require(code == b"0\n", f"{path.stem} failed with status {code!r}")
    for ext in ("exit", "json"):
        if "jax" in modes and ext == "json":
            names.update(f"{r['case']}-{r['seed']}-fixture" for r in orders)
        require(
            {p.stem for p in root.glob("*." + ext)} == names,
            f"missing or extra {ext} file",
        )
    versions = (root / "versions.txt").read_bytes()
    meta = {
        "worker": worker.split()[0],
        "protocol": protocol(study),
        "versions": sha(versions),
        "orders": sha(b"".join(map(line, orders))),
    }
    return meta, orders, versions


def source(root, study=PUBLICATION):
    meta, orders, versions = collection(root, study)
    return line(meta) + b"".join(
        line(compact(root, o, study.modes)) for o in orders
    ), versions


def check_run(run, *, jax=False):
    extra = set() if jax else {"publication_ns", "adoption_ns"}
    require(
        run.keys()
        == extra
        | {
            "times_ns",
            "setup_ns",
            "peak_kib",
            "gpu_mib",
            "sha256",
            "exit",
        }
        and re.fullmatch(DIGEST, run["sha256"])
        and type(run["exit"]) is int
        and run["exit"] == 0
        and valid_block(run["times_ns"], 34)
        and all(type(run[k]) is int and run[k] > 0 for k in ("peak_kib", "setup_ns"))
        and (
            run["gpu_mib"] is None
            or (type(run["gpu_mib"]) is int and run["gpu_mib"] >= 0)
        ),
        "bad process, timing or memory record",
    )
    if not jax:
        require(
            valid_block(run["publication_ns"], 34)
            and all(
                a <= b
                for a, b in zip(run["publication_ns"], run["times_ns"], strict=True)
            )
            and type(run["adoption_ns"]) is int
            and 0 < run["adoption_ns"] <= run["setup_ns"],
            "bad process publication times",
        )


def witness(record, size, modes=MODES):
    left, right = modes
    require(
        record["length"] == size
        and all(re.fullmatch(DIGEST, record[m]) for m in modes),
        "bad array digest or length",
    )
    fields = {"length", *modes}
    if record[left] == record[right]:
        require(record.keys() == fields, "unexpected mismatch")
        return None
    require(record.keys() == fields | {"difference"}, "missing mismatch")
    diff = record["difference"]
    i, n, x, y = diff["index"], diff["count"], diff[left], diff[right]
    require(
        diff.keys() == {"index", "count", "max_abs", *modes}
        and type(i) is type(n) is int
        and 0 <= i < size
        and 1 <= n <= size - i
        and finite(x)
        and finite(y)
        and F32.pack(x) != F32.pack(y)
        and finite(diff["max_abs"])
        and abs(x - y) <= diff["max_abs"],
        "bad mismatch witness",
    )
    return [i, x, y, n, diff["max_abs"]]


def failures(pair, modes=MODES):
    case = pair["trial"]["case"]
    for mode in modes:
        check_run(pair[mode])
    if diff := witness(pair["losses"], STEPS[-1], modes):
        yield [diff[0] + 1, "losses", *diff]
    for step, check in zip(STEPS, pair["checks"], strict=True):
        require(step == check["step"], "different checkpoint")
        expected = step if step < 1090 else None
        a, b = check["clock"]
        require(all(x is None or type(x) is int for x in (a, b)), "invalid clock")
        if a != expected or b != expected:
            yield [step, "clock", "-", a, b, "-", "-"]
        x, y = check["quality"]
        for v in (x, y):
            require(
                finite(v)
                and v >= 0
                and (case == "mse-wide" or (v <= 1 and 512 * v == int(512 * v))),
                "invalid validation measure",
            )
        # The probe accumulates the validation measure in f64 even though the predictions, parameters, moments, and losses are f32.
        if x != y:
            yield [step, "quality", "-", x, y, 1, abs(x - y)]
        for label, size in sizes(case).items():
            if diff := witness(check[label], size, modes):
                yield [step, label, *diff]


def restore(data, versions, study=PUBLICATION):
    require(
        versions.isascii()
        and b"NVIDIA A16" in versions
        and b"rustc 1.100.1" in versions
        and not re.search(rb"[/@\\]", data + versions),
        "invalid package list or private path",
    )
    meta, *pairs = map(json.loads, data.splitlines())
    orders = [pair["trial"] for pair in pairs]
    schedule(orders, study)
    require(
        meta
        == {
            "worker": meta["worker"],
            "protocol": protocol(study),
            "versions": sha(versions),
            "orders": sha(b"".join(map(line, orders))),
        }
        and re.fullmatch(DIGEST, meta["worker"]),
        "different protocol, versions, worker, or orders",
    )
    cases = {case: [] for case in CASES}
    for pair in pairs:
        pair["issues"] = list(failures(pair, study.modes))
        cases[pair["trial"]["case"]].append(pair)
    return cases


def both(render, modes=MODES):
    return " / ".join(render(mode) for mode in modes)


def blocks(trials, key, modes=MODES):
    return [[t[m][key][3:] for t in trials] for m in modes]


def timing(trials, batch, modes=MODES):
    times = blocks(trials, "times_ns", modes)
    paired = compare_blocks(*times)
    p50, p95s = [[median(map(q, side)) for side in times] for q in (median, p95)]
    return [
        *(" / ".join(f"{v / 1e6:.3f}" for v in row) for row in (p50, p95s)),
        " / ".join(f"{32 * batch * 1e9 / x:,.0f}" for x in p50),
        *[f"{r['median_ratio']:.4f}" for r in paired.values()],
        " / ".join(str(sum(x < 1 for x in r["ratios"])) for r in paired.values()),
    ]


def costs(trials, ok, modes=MODES):
    def device(m):
        values = [t[m]["gpu_mib"] for t in trials if t[m]["gpu_mib"] is not None]
        suffix = "" if len(values) == len(trials) else f" ({len(values)}/{len(trials)})"
        return f"{max(values)}" + suffix if values else "missing"

    values = ["-"] * 4
    if ok:
        values = [
            " / ".join(
                f"{median(t[m][key] for t in trials) / scale:.3f}" for m in modes
            )
            for key, scale in (("setup_ns", 1e6), ("adoption_ns", 1e3))
        ]
        pub = blocks(trials, "publication_ns", modes)
        values.extend(
            " / ".join(f"{median(map(q, side)) / 1e3:.3f}" for side in pub)
            for q in (median, p95)
        )
    return [
        *values,
        both(lambda m: f"{max(t[m]['peak_kib'] for t in trials) / 1024:.2f}", modes),
        both(device, modes),
    ]


def tables(cases, study=PUBLICATION):
    modes = study.modes
    speed, overhead, quality, issues = [], [], [], []
    for case, trials in cases.items():
        good = sum(not t["issues"] for t in trials)
        ok = good == len(trials)
        values = (
            timing(trials, CASES[case][0], modes) if ok else ["withheld", *(["-"] * 5)]
        )
        speed.append([case, *values])
        overhead.append([case, *costs(trials, ok, modes)])
        metric = "MAE" if case == "mse-wide" else "Accuracy"
        scores = []
        for i in range(len(STEPS)):
            means = [
                fmean(t["checks"][i]["quality"][m] for t in trials) for m in (0, 1)
            ]
            scores.append(" / ".join(f"{x:.6f}" for x in means))
        quality.append([case, metric, good, *scores])
        issues.extend(
            [case, t["trial"]["seed"], *row] for t in trials for row in t["issues"]
        )
    yield from table(
        "Case,P50,P95,Rows per Second,Paired P50,Paired P95,Lower Counts", speed
    )
    yield ""
    yield from table(
        "Case,Setup,Adoption,Publication P50,Publication P95,Peak RSS,Device Sample",
        overhead,
    )
    yield ""
    yield from table(
        "Case,Measure,Passed,Step 33,Step 129,Step 1089,Step 1090", quality
    )
    if issues:
        yield ""
        left, right = (m.title() for m in modes)
        yield from table(
            f"Case,Seed,Step,Field,First Index,{left},{right},Differences,Maximum Gap",
            issues,
        )


def arguments(description, *, select=False):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--directory", type=Path)
    if select:
        choices(cli)
    cli.add_argument("--create", action="store_true")
    cli.add_argument("--readme", action="store_true")
    args = cli.parse_args()
    if args.create and not args.raw:
        cli.error("--create needs --raw")
    return args


def archive(args, study, audit, report):
    directory = args.directory or study.directory
    path = directory / ARCHIVE
    info = directory / "versions.txt"
    if args.raw:
        data, versions = audit(args.raw)
        if path.exists():
            require(data == gzip.decompress(path.read_bytes()), "different raw reports")
        if info.exists():
            require(versions == info.read_bytes(), "different raw versions")
    else:
        data, versions = gzip.decompress(path.read_bytes()), info.read_bytes()
    output = "\n".join(report(data, versions))
    if args.readme:
        doc = (directory / "README.md").read_text()
        require(
            sha(data) in doc and all(t in doc for t in output.split("\n\n")),
            "stale archive or tables",
        )
    if args.create:
        directory.mkdir(exist_ok=True)
        for file, content in ((info, versions), (path, gzip.compress(data, mtime=0))):
            if not file.exists():
                with file.open("xb") as out:
                    out.write(content)
    print(sha(data))
    print(output)


if __name__ == "__main__":
    options = arguments(__doc__, select=True)
    archive(
        options,
        options.study,
        lambda path: source(path, options.study),
        lambda data, versions: tables(
            restore(data, versions, options.study), options.study
        ),
    )
