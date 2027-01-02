"""Recompute the earlier Rust and JAX ratios without the training frameworks."""
# usage: python3 -BS replay.py DIRECTORY [--published]

import argparse
import hashlib
import json
import math
import re
import sys
import tarfile
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ARMS = ("rust", "jax")
TRAINING = {
    "cpu": ("q", "q_dqn"),
    "cpu5": ("q_schedule", "q_step", "q_schedule_step"),
    "gpu": ("q_burn", "q_graph"),
}
SHAPES = (
    (32, 2, 32, None),
    (1024, 2, 128, None),
    (256, 8, 64, None),
    (256, 32, 64, None),
    (1024, 8, 64, 1),
)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(folder, source, names):
    name = f"{source}.tgz"
    path = folder / name
    digests = {
        file: key
        for key, file in (
            line.split("  ")
            for line in (HERE / "inputs.sha256").read_text().splitlines()
        )
    }
    require(not path.is_symlink() and path.is_file(), name)
    with path.open("rb") as stream:
        require(
            hashlib.file_digest(stream, "sha256").hexdigest() == digests[name], name
        )
        stream.seek(0)
        result = {}
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for entry in archive:
                key = entry.name.removeprefix("./")
                if key not in names:
                    continue
                require(
                    entry.isfile() and key not in result and 0 < entry.size <= 200000,
                    key,
                )
                with archive.extractfile(entry) as f:
                    result[key] = f.read().decode()
    require(set(result) == set(names), source)
    return result


def timings(phase):
    pairs = list(zip(*(phase[arm]["blocks_ns"] for arm in ARMS), strict=True))
    require(
        len(pairs) == 12
        and all(len(row) == 21 and min(row) > 0 for pair in pairs for row in pair),
        "clock shape",
    )
    return [
        median(summary(a) / summary(b) for a, b in pairs)
        for summary in (median, lambda x: sorted(x)[19])
    ]


def quality(phase, task, operation):
    rust, jax = (phase[arm] for arm in ARMS)
    require(len(rust["losses"]) == (64 if operation == "train" else 0), "loss count")
    for field in ("mean", "start"):
        require(rust["quality"][field] == jax["quality"][field], field)
    diffs = []

    def gap(label, a, b):
        require(math.isfinite(a) and math.isfinite(b), label)
        if abs(a - b) > 5e-6 + 5e-5 * abs(b):
            diffs.append((task, operation, label, abs(a - b)))
        return abs(a - b)

    losses = [
        gap(("loss", i), a, b)
        for i, (a, b) in enumerate(zip(rust["losses"], jax["losses"], strict=True))
    ]
    scores = []
    for i, (xs, ys) in enumerate(zip(rust["values"], jax["values"], strict=True)):
        require(xs.index(max(xs)) == ys.index(max(ys)), f"action {task}/{i}")
        scores.extend(
            gap(("q", i, j), a, b) for j, (a, b) in enumerate(zip(xs, ys, strict=True))
        )
    return diffs, max(losses, default=0), max(scores), len(scores), len(rust["values"])


def fits(folder, reader=read):
    workloads = {}
    for source, cases in TRAINING.items():
        files = reader(folder, source, [f"{name}.json" for name in cases])
        for label in cases:
            result = json.loads(files[f"{label}.json"])
            cpu = source.startswith("cpu")
            require(
                result["first_operation"] == "infer"
                and result["pair_unit"] == "block"
                and result["workers"] == (1 if cpu else 2)
                and result["jax_cpu_dispatch"] == ("inline" if cpu else "auto")
                and result["check_repeats"] is False,
                label,
            )
            rows = []
            failures = []
            checked = []
            for item in result["results"].values():
                spec = item["spec"]
                task = spec["task"]
                require(
                    item["jax_cpu_async"] is (False if cpu else None)
                    and item["jax_unroll"] == 1
                    and item["jax_compact"] == (spec["boundary"] == "step")
                    and not item["jax_static"]
                    and not item["jax_powi"],
                    f"JAX control settings for {label}",
                )
                require(
                    (
                        spec["seed"],
                        spec["steps"],
                        spec["batch"],
                        spec["hidden"],
                        spec["sync"],
                    )
                    == (41, 64, 64, 64, 8),
                    label,
                )
                digest = item["workload_sha256"]
                require(
                    workloads.setdefault((task, spec["method"]), digest) == digest, task
                )
                values = []
                for op in ("train", "infer"):
                    values.extend(timings(item[op]))
                    diffs, *gaps = quality(item[op], task, op)
                    failures.extend(diffs)
                    checked.append(gaps)
                for arm in ARMS:
                    ready = item["ready_ns"][arm]
                    require(
                        ready == item["setup_ns"][arm] + item["infer"][arm]["first_ns"],
                        "ready",
                    )
                    values.extend(
                        [
                            ready / 1e6,
                            item["memory"][arm]["peak_mib"],
                            item["train"][arm]["first_ns"] / 1e6,
                        ]
                    )
                rows.append(values)
            require(
                len(rows) == 3
                and len(failures) == 1
                and failures[0][:3] == ("inventory", "train", ("q", 7, 2)),
                label,
            )
            loss, q, scores, actions = zip(*checked, strict=True)
            require(sum(scores) == 494 and sum(actions) == 122, "quality count")
            yield (
                label,
                [median(column) for column in zip(*rows, strict=True)],
                [max(loss), max(q), failures[0][-1]],
            )


def planners(folder, reader=read):
    for source, names in [
        ("cpu4", ("search_planners", "search_planners_one")),
        ("gpu4", ("search_planners",)),
    ]:
        for name, log in reader(
            folder, source, [f"{item}.log" for item in names]
        ).items():
            arm = (
                "Rust x4"
                if source == "cpu4" and name == "search_planners.log"
                else "Rust"
            )
            text = log.splitlines()

            def extract(suffix, arm=arm, text=text):
                found = {}
                for which in (arm, "JAX", "Mctx"):
                    data = [
                        row for row in text if row.startswith(f"{which}, {suffix} ")
                    ]
                    require(len(data) == len(SHAPES), which)
                    found[which] = data
                return found

            groups = [
                f"{n} roots, {width} actions, {visits} visits, depth {d}"
                for n, width, visits, d in SHAPES
            ]
            require(
                [line for line in text if re.match(r"^\d+ roots, ", line)] == groups,
                "shapes",
            )
            first, warm = extract("first"), extract("median")
            for i, work in enumerate(SHAPES):
                left, right = (
                    first[arm][i].split(", best ")[1],
                    first["JAX"][i].split(", best ")[1],
                )
                require(
                    left == right and float(left.split("moves differing ")[1]) == 0,
                    "choice",
                )
                times = []
                for which in (arm, "JAX", "Mctx"):
                    boot = float(first[which][i].split("first ")[1].split(" ms")[0])
                    p50, p95 = map(
                        float,
                        re.search(
                            r"median ([0-9.]+) ms, p95 ([0-9.]+) ms", warm[which][i]
                        ).groups(),
                    )
                    require(boot > 0 and 0 < p50 <= p95, "time")
                    times.extend((boot, p50, p95))
                yield source, arm, work, times


def published_files(folder, source, names):
    """Read an already verified subset using the names in the full archives."""
    return {name: (folder / source / name).read_text() for name in names}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument(
        "--published", action="store_true", help="review the public measurement subset"
    )
    args = cli.parse_args()
    reader = read
    if args.published:
        sys.path.insert(0, str(HERE.parents[1]))
        from published import verify

        verify(args.folder, "engines")
        reader = published_files
    print(
        "Training ratios P50 P95, inference ratios P50 P95, then each arm's ready ms, RSS MiB and first fit ms. Absolute maxima for loss, Q and failed check."
    )
    for label, stats, errors in fits(args.folder, reader):
        print(label, *(f"{s:.7g}" for s in stats + errors))
    print("First, median and P95 in ms, respectively for Rust, JAX and Mctx")
    for record in planners(args.folder, reader):
        print(*record)
