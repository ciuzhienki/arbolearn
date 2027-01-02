"""Replay CUDA panel measurements in float64 and audit risk and fit time by seed."""

import gzip
import json
from collections import Counter, defaultdict
from statistics import geometric_mean, median

import numpy as np
from accuracy import require
from accuracy_review import choices, metrics, pair
from graphics import ARMS, BLOCK, arguments
from reference import replay


def repeat(row):
    gaps = {}
    extra = row["extra"]
    times = [sum(x["times_ns"]) for x in extra]
    require(
        extra and sum(times) >= 80_000_000 > sum(times[:-1]), "preconditioning time"
    )
    for record, size in (
        (row["warmup"], 1),
        (row["warm"], 3),
        *((part, 4) for part in extra),
    ):
        require(
            len(record["times_ns"]) == size and min(record["times_ns"]) > 0, "warmup"
        )
        for field in ("losses", "values"):
            convert = np.concatenate if field == "values" else np.asarray
            actual, final = (convert(source[field]) for source in (record, row["fit"]))
            require(actual.shape == final.shape, "different output sizes")
            gap = abs(actual - final)
            require(np.all(gap <= 5e-6 + 5e-5 * abs(final)), "unstable repeated fit")
            gaps[field] = max(gaps.get(field, 0.0), float(gap.max()))
    return gaps


def check(root, jobs, phase):
    config = json.loads((root / "design.json").read_text())
    require(config["jobs"] == json.loads(json.dumps(jobs)), "changed jobs")
    require(len(config["affinity"]) == 2, "host placement")
    require(set(config["workers"]) == set(ARMS), "worker names")
    require(len(set(config["workers"].values())) == 2, "duplicate binary")
    elapsed = (int((root / "end.txt").read_text()) - config["start"]) / 1e9
    print("device", config["device"], "seconds", elapsed)
    paths = set()
    buckets = defaultdict(lambda: defaultdict(list))
    reports = defaultdict(list)
    order = defaultdict(list)
    by_shape = defaultdict(list)
    alerts = Counter()
    details = {}
    for group, tag, spec, arms in jobs:
        values = {}
        common = None
        for arm in arms:
            path = root / f"{tag}-{arm}.json.gz"
            paths.add(path)
            with gzip.open(path, "rt") as f:
                row = json.load(f)
            header = row["header"]
            require(header["backend"] == "gpu", "backend")
            require(header["problem"]["spec"] == spec, "spec")
            require(
                all(
                    header["build"][k]
                    for k in ("cube_lt", "grouped_adam", "joint_rows", "eager_cuda")
                ),
                "wrong graph configuration",
            )
            state = header["problem"], header["weights"], header["build"]
            if common is None:
                common = state
                exact = replay(header, configured=True)
                secondary = replay(header)
            require(common == state, "inputs")
            repeat_delta = repeat(row)
            result = metrics(row, exact, block=BLOCK)
            nominal = metrics(row, secondary, block=BLOCK)
            result["nominal_q"] = nominal["q"]
            result["nominal_online"] = nominal["online"]
            result["moves"] = choices(row["fit"]["values"])
            for k, diff in repeat_delta.items():
                result["repeat_" + k] = diff
            for k, value in result.items():
                if k not in ("disagreements", "moves", "excess"):
                    reports[arm, k].append(value)
            reports[arm, "wrong"].append(len(result["disagreements"]))
            if row["memory"]["allocator"] is not None:
                reports[arm, "reserved"].append(
                    row["memory"]["allocator"]["reserved_bytes"]
                )
            values[arm] = result
        ratios, risks, changes = pair(values["base"], values["wider"])
        alerts.update(risks)
        for k, ratio in ratios.items():
            buckets[k][group].append(ratio)
        order[arms[0]].append(ratios["warm"])
        by_shape[spec["method"], spec["steps"]].append(ratios["warm"])
        if risks:
            print("inspect", tag, risks, changes, spec["task"], spec["method"])
        details[tag] = {
            "results": values,
            "ratios": ratios,
            "flags": risks,
            "changes": changes,
        }
    require(paths == set(root.glob("*.json.gz")), "extra measurements")
    print("cases", len(jobs), "risks", dict(alerts))
    for arm in ARMS:
        print(
            arm,
            "max",
            {
                k: max(v)
                for (a, k), v in reports.items()
                if a == arm and ("max" in k or k.startswith("repeat_"))
            },
        )
        print(
            arm,
            "median",
            {
                k: median(v)
                for (a, k), v in reports.items()
                if a == arm
                and k in ("wall", "setup", "first", "warm", "q", "online", "reserved")
            },
        )
        print(
            arm,
            "wrong",
            sum(reports[arm, "wrong"]),
            "over",
            sum(x > 0.001 for x in reports[arm, "q_max"]),
        )
    for key, data in (("order", order), ("shapes", by_shape)):
        print(key, {k: round(median(v), 5) for k, v in data.items()})
    passed = phase != "development"
    for key, by_seed in buckets.items():
        if phase == "development":
            print(key, geometric_mean(by_seed[0]))
            continue
        require(all(len(v) == 12 for v in by_seed.values()), "incomplete seed")
        summary = sorted(geometric_mean(v) for v in by_seed.values())
        center = median(summary)
        bound = center if phase == "validation" else summary[-2]
        print(key, center, summary[1], summary[-2], max(summary))
        if key in ("q", "online", "warm"):
            passed &= bound < (1.10 if key == "warm" else 0.85)
    print("typical", passed if phase != "development" else "development only")
    return details


if __name__ == "__main__":
    args, schedule = arguments()
    records = check(args.destination, schedule, args.phase)
    args.destination.joinpath("review.json").write_text(
        json.dumps(records, allow_nan=False)
    )
