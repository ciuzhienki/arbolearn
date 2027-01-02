"""Recompute every paired training error from raw traces, with no JAX dependency."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median

import numpy as np
from accuracy import ARMS, KEYS, SIZES, cases, recorded, require
from option import stable
from reference import replay


def differences(x, y):
    x, y = np.asarray(x), np.asarray(y)
    require(x.shape == y.shape and x.size > 0, "wrong shape")
    delta = x - y
    require(np.isfinite(delta).all(), "nonfinite trace")
    return float(np.sqrt(np.mean(delta**2))), float(np.max(np.abs(delta)))


def choices(q):
    return tuple(int(np.argmax(x)) for x in q)


def compare_repeat(reference, current):
    require(tuple(reference) == tuple(current), "different arms or order")
    for arm, original in reference.items():
        before, after = (
            json.dumps(stable(row), sort_keys=True, allow_nan=False)
            for row in (original, current[arm])
        )
        require(before == after, f"non-timing difference for {arm}")


def metrics(result, oracle, *, block=5):
    losses, rows, weights, targets = oracle
    fit = result["fit"]
    q = fit["values"]
    require(list(map(len, q)) == list(map(len, rows)), "wrong row widths")
    actions = choices(q)
    output = {}
    for label, a, b in (
        ("q", np.concatenate(q), np.concatenate(rows)),
        ("loss", fit["losses"], losses),
        ("online", result["model"]["online"], weights),
        ("target", result["model"]["target"], targets),
    ):
        output[label], output[label + "_max"] = differences(a, b)
    errors = abs(np.concatenate(q) - np.concatenate(rows))
    output["excess"] = {
        int(i): float(errors[i]) for i in np.flatnonzero(errors > 0.001)
    }
    output["disagreements"] = [
        i for i, (x, y) in enumerate(zip(actions, choices(rows), strict=True)) if x != y
    ]
    times = fit["times_ns"]
    require(len(times) == block and min(times) > 0, "incomplete timing block")
    output["warm"] = median(times)
    output["first"] = result["warmup"]["times_ns"][0]
    output["setup"] = result["header"]["setup_ns"]
    output["wall"] = result["total_ns"]
    output.update(result["quality"])
    return output


def measure(raw, config, arms):
    require(tuple(raw) == arms, "incorrect launch order")
    common = None
    result = {}
    for arm in arms:
        row = raw[arm]
        header = row["header"]
        problem = header["problem"]
        program, engine = arm.split("-")
        require(header["build"]["cpu_fast"] == (program != "stock"), "features")
        require(problem["spec"] == config | {"engine": engine}, "settings")
        require(
            all(row["fit"][f] == row["warmup"][f] for f in ("losses", "values")),
            "unstable repeats",
        )
        state = (header["weights"], problem | {"spec": config})
        if common is None:
            common = state
            configured = replay(header, configured=True)
            nominal = replay(header)
        require(state == common, "changed inputs across arms")
        record = metrics(row, configured)
        second = metrics(row, nominal)
        record["nominal_q"] = second["q"]
        record["nominal_online"] = second["online"]
        record["moves"] = choices(row["fit"]["values"])
        result[arm] = record
    return result


def pair(base, candidate):
    fields = ("q", "online", "warm", "loss", "target", "nominal_q", "nominal_online")
    ratios = {k: max(candidate[k], 1e-15) / max(base[k], 1e-15) for k in fields}
    changes = [
        i
        for i, (a, b) in enumerate(zip(base["moves"], candidate["moves"], strict=True))
        if a != b
    ]
    flags = {
        "mean_drop": base["mean"] - candidate["mean"] > 0.001,
        "start_drop": base["start"] - candidate["start"] > 0.001,
        "new_disagreement": bool(
            set(candidate["disagreements"]) - set(base["disagreements"])
        ),
        "q_harm": candidate["q_max"] - base["q_max"] > 0.001,
        "new_q": bool(candidate["excess"].keys() - base["excess"].keys()),
        "worse_q": any(
            err - base["excess"][i] > 0.001
            for i, err in candidate["excess"].items()
            if i in base["excess"]
        ),
        "changed": bool(changes),
    }
    return ratios, [f for f, active in flags.items() if active], changes


def summary(directory, key, phase, fresh=False, *, repeat_from=None):
    settings = json.loads((directory / "inputs.json").read_text())
    require(
        len(settings["affinity"]) == 1 and settings["cpu_threads"] == "1",
        "worker affinity",
    )
    if key is None:
        require(not fresh, "fresh panels require a key")
        if repeat_from is not None:
            require(
                settings.get("grid_source") == "archive"
                and settings["key"] == KEYS[phase],
                "expected a new collection on the original grid",
            )
        jobs = recorded(repeat_from or directory, phase)
    else:
        require(settings["key"] == hashlib.sha256(key).hexdigest(), "wrong key")
        jobs = cases(key, phase, fresh)
    counters = defaultdict(Counter)
    table = {}
    groups = defaultdict(lambda: defaultdict(list))
    total = defaultdict(list)
    outcomes = defaultdict(list)
    seen = set()
    for group, tag, config, order in jobs:
        path = directory / f"{tag}.json.gz"
        seen.add(path)
        with gzip.open(path, "rt") as stream:
            raw = json.load(stream)
        if repeat_from is not None:
            with gzip.open(repeat_from / path.name, "rt") as stream:
                compare_repeat(json.load(stream), raw)
        rows = measure(raw, config, order)
        table[tag] = {"config": config, "rows": rows, "checks": {}}
        for arm, result in rows.items():
            for name, value in result.items():
                if name not in ("disagreements", "moves", "excess"):
                    total[arm, name].append(value)
        for engine in ("burn", "schedule"):
            old = rows["base-" + engine]
            new = rows["wider-" + engine]
            ratios, flags, changes = pair(old, new)
            table[tag]["checks"][engine] = {
                "ratios": ratios,
                "flags": flags,
                "changes": changes,
            }
            counters[engine].update(flags)
            for field, value in ratios.items():
                groups[engine, field][group].append(value)
            for field in (
                "mean",
                "start",
                "q_max",
                "loss_max",
                "online_max",
                "target_max",
            ):
                outcomes[engine, field].append(new[field] - old[field])
    require(seen == set(directory.glob("*.json.gz")), "unexpected trace")
    print("cases", len(seen), "flags", dict(counters))
    for arm in ARMS:
        print(
            arm,
            "q online median",
            *(f"{median(total[arm, k]):.4g}" for k in ("q", "online")),
            "maxima",
            *(
                f"{max(total[arm, k]):.4g}"
                for k in ("q_max", "loss_max", "online_max", "target_max")
            ),
            "ns",
            *(round(median(total[arm, k])) for k in ("setup", "first", "warm", "wall")),
        )
    passed = True
    for (engine, field), buckets in groups.items():
        stats = sorted(
            geometric_mean(values) for i, values in buckets.items() if i < SIZES[phase]
        )
        require(
            len(stats) == SIZES[phase] and all(len(v) == 12 for v in buckets.values()),
            "incomplete grid",
        )
        lo, hi = (stats[4], stats[-5]) if len(stats) == 24 else (stats[0], stats[-1])
        center = median(stats)
        print(engine, field, *(f"{x:.6g}" for x in (center, lo, hi, max(stats))))
        if field in ("q", "online", "warm"):
            passed &= (hi if len(stats) == 24 else center) < (
                1.10 if field == "warm" else 0.85
            )
    for (engine, field), changes in sorted(outcomes.items()):
        print("delta", engine, field, f"{min(changes):.5g}", f"{max(changes):.5g}")
    print("typical", passed)
    return table


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("phase", choices=KEYS)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--key", type=Path)
    source.add_argument(
        "--archive", action="store_true", help="verify the original archive"
    )
    source.add_argument(
        "--repeat-from", type=Path, help="review a new collection on this archived grid"
    )
    cli.add_argument("--fresh", action="store_true")
    cli.add_argument("--save", type=Path)
    opts = cli.parse_args()
    data = summary(
        opts.directory,
        opts.key.read_bytes() if opts.key else None,
        opts.phase,
        opts.fresh,
        repeat_from=opts.repeat_from,
    )
    if opts.save:
        with opts.save.open("x") as stream:
            json.dump(data, stream, allow_nan=False)
