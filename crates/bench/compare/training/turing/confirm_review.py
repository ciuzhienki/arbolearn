"""Audit process starts, replay identities, numerical checks, and paired T4 timings."""

import argparse
import hashlib
import json
import math
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from confirm import BLOCK, SIZE, schedule
from panel import TASKS

KEYS = {
    "a": "ff5d4380022cea599625e2330f726a6e0be41cf9e508e4a0c65f0d8366d88ef4",
    "b": "b0d1cf7ffc67658c25bee8f37e01b8034ba01e2166944b60edb0b3faaa2b6012",
    "c": "a7e533ea3099185a9ba23b06330578d8a559f666478773f6a79494d3cef01304",
}
KEYS["aligned"] = KEYS["c"]
RECEIPTS = {
    "development": "452df7e25515ecae7743c9802d93aa6ea22f19f5dd94826ef7e7570327d51eac",
    "validation": "0abd2d24dde14ebd25e231c5b9c1e835eabb7b39c9b5ba24fed22661461abd41",
    "c": "1f9fd8b2e822d5176d0d321157467787a2af6be6e9a02529fb9e26ad669eb554",
    "a": "a7285983e328dff2afbf6f043cefa502beb8d72e488323b342711b1a518726ad",
    "aligned": "4d3033635bfe41066b0b040f234992843a54ca6aa13eb7ec026411823b49c527",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def validated(path, programs, seed, comparator):
    d = read(path)
    peer = "jax" if comparator == "jax" else "reference"
    require(d["program_sha256"] == programs["lt"] and d["peer"] == peer, "wrong worker")
    require(d["check_trace"] and d["check_repeats"], "full verification missing")
    if peer == "reference":
        require(d["reference_sha256"] == programs["stock"], "stock changed")
    require(
        d["workers"] == 2
        and d["pair_unit"] == "process"
        and d["isolated_workers"]
        and d["warmup"] == 3
        and d["warmup_ms"] == 800
        and d["warmup_source"] == "self"
        and d["first_operation"] == "train"
        and d["blocks"] == 2
        and d["diagnostics_enabled"],
        "unexpected conditions",
    )
    require(d["calls_per_block"] == {"train": BLOCK, "infer": BLOCK}, "block size")
    require(set(d["results"]) == {f"{task}-double-{seed}" for task in TASKS}, "cases")
    for task in TASKS:
        row = d["results"][f"{task}-double-{seed}"]
        spec = row["spec"]
        require(
            spec["task"] == task
            and spec["seed"] == seed
            and spec["method"] == "double"
            and spec["steps"] == spec["batch"] == spec["hidden"] == 64
            and spec["boundary"] == "fit"
            and spec["engine"] == spec["inference"] == "graph"
            and spec["gamma"] == 0.95
            and spec["rate"] == 0.004
            and spec["sync"] == 8,
            "settings",
        )
        require(row["backend"] == "gpu" and row["build"]["cube_lt"], "Lt required")
        require(
            [item["first"] for item in row["starts"]] == ["rust", peer], "process order"
        )
        if peer == "jax":
            require(
                row["jax_unroll"] == 8
                and row["jax_powi"]
                and not row["jax_static"]
                and not row["jax_compact"],
                "JAX configuration",
            )
        else:
            require(not row["reference_build"]["cube_blas"], "incorrect stock")
        yield task, peer, row


def timing(record, run, op):
    calls = record["blocks_ns"]
    require(len(calls) == 2 and len(calls[run]) == BLOCK, "missing calls")
    times = sorted(calls[run])
    require(all(type(x) is int and x > 0 for x in times), "invalid timing")
    return {op: times[20] / 1e3, op + "_p95": times[38] / 1e3}


def break_even(start, lt, jax):
    """Fits needed for a fresh Lt worker to catch an already warm JAX worker."""
    ready = start["setup_ns"]["rust"] + start["first_ns"]["train"]["rust"]
    if ready <= jax:
        return 1
    if lt >= jax:
        return None
    # After the first fit the remaining n - 1 fits cost the Lt block median.
    return 1 + (ready - jax + (jax - lt) - 1) // (jax - lt)


def interval(ratios):
    r = sorted(ratios)
    require(len(r) == SIZE and all(math.isfinite(x) and x > 0 for x in r), "panel")
    return median(r), r[1], r[-2]


def verify_receipt(out, path, phase):
    """Verify returned records when the random inputs cannot be reopened."""
    require(
        phase in RECEIPTS
        and hashlib.sha256(path.read_bytes()).hexdigest() == RECEIPTS[phase],
        "unregistered result archive",
    )
    names = set()
    with tarfile.open(path, "r:gz") as archive:
        for item in archive:
            if item.isdir() and item.name == ".":
                continue
            name = item.name.removeprefix("./")
            require(
                item.isfile()
                and name
                and name == Path(name).name
                and name not in (".", "..")
                and name not in names,
                "archive member",
            )
            record = out / name
            require(
                not record.is_symlink()
                and record.read_bytes() == archive.extractfile(item).read(),
                f"changed record {name}",
            )
            names.add(name)
    require(names == {p.name for p in out.iterdir()}, "unexpected result files")


def archived_schedule(out, path, phase):
    verify_receipt(out, path, phase)
    yield from recorded_schedule(out)


def recorded_schedule(out):
    """Recover paired assignments from a set of authenticated result files."""
    seeds = set()
    for index in range(SIZE):
        record = read(out / f"{index:02}-jax.json")
        (seed,) = {case["spec"]["seed"] for case in record["results"].values()}
        require(seed not in seeds, "repeated seed")
        seeds.add(seed)
        for peer in ("jax", "stock") if index % 2 == 0 else ("stock", "jax"):
            yield f"{index:02}-{peer}", seed, peer


def review(out, key, phase, fresh=False, *, archive=None, published=False):
    if published:
        require(key is None and archive is None and not fresh, "recorded inputs only")
        digest = KEYS[phase]
        jobs = list(recorded_schedule(out))
    elif archive is None:
        digest = hashlib.sha256(key).hexdigest()
        require(fresh or KEYS[phase] == digest, "key")
        jobs = list(schedule(key))
    else:
        require(key is None and not fresh, "archive replay cannot generate requests")
        digest = KEYS[phase]
        jobs = list(archived_schedule(out, archive, phase))
    require((out / "key.sha256").read_text().strip() == digest, "remote key")
    require(not read(out / "failures.json"), "recorded failure")
    programs = read(out / "programs.json")
    require(len(programs) == len(set(programs.values())) == 2, "program identity")
    if not published:
        events = [json.loads(s) for s in (out / "steps.jsonl").read_text().splitlines()]
        require(all(e["exit"] == 0 for e in events), "failed worker")
        require(
            [e["name"] for e in events]
            == [
                "rustc",
                "device",
                "packages",
                "build-stock",
                "build-lt",
                *(n for n, _, _ in jobs),
            ],
            "steps",
        )
        print(
            phase,
            (out / "device.log").read_text().strip(),
            "wall and builds s",
            *(
                round(n / 1e9, 3)
                for n in (
                    sum(e["ns"] for e in events),
                    events[3]["ns"],
                    events[4]["ns"],
                )
            ),
        )
    matched = {}
    ratios = defaultdict(lambda: defaultdict(list))
    cells = defaultdict(list)
    values = defaultdict(list)
    checks = defaultdict(list)
    missing = defaultdict(int)
    moves = []
    crossovers = []
    for name, seed, comparator in jobs:
        for task, peer, case in validated(
            out / f"{name}.json", programs, seed, comparator
        ):
            signature = case["replay_sha256"], case["workload_sha256"]
            require(
                matched.setdefault((task, seed), signature) == signature,
                "changed replay",
            )
            for field, delta in case["weight_gap"].items():
                checks[peer, field].append(delta)
            for op in ("infer", "train"):
                row = case[op]
                for field in ("mean", "start"):
                    checks[peer, field].append(
                        abs(row["rust"]["quality"][field] - row[peer]["quality"][field])
                    )
                for field, delta in row["gap"].items():
                    checks[peer, op + "_" + field].append(delta)
                for side in ("rust", peer):
                    record = row[side]
                    for field in ("max_repeat_delta", "max_loss_repeat_delta"):
                        checks[peer, field].append(record[field])
                for i in row["policy_disagreement_pairs"]:
                    changes = case["starts"][i]["policy_difference"][op]["states"]
                    moves.append((name, task, i, op, changes))
                if op == "train":
                    for number in row["clocks"]["relative_spread"]:
                        if number is None:
                            missing[peer, "clocks"] += 1
                        else:
                            values[peer, peer, "clock_spread"].append(number)
            for run, start in enumerate(case["starts"]):
                if peer == "jax":
                    lt, warm = (
                        median(case["train"][side]["blocks_ns"][run])
                        for side in ("rust", "jax")
                    )
                    crossovers.append(break_even(start, lt, warm))
                pair = {}
                for side in ("rust", peer):
                    fields = pair[side] = {}
                    for op in ("infer", "train"):
                        fields.update(timing(case[op][side], run, op))
                    fields["setup"] = start["setup_ns"][side] / 1e6
                    fields["first"] = start["first_ns"]["train"][side] / 1e6
                    fields["ready"] = fields["setup"] + fields["first"]
                    for field in ("peak_mib", "gpu_resident_mib"):
                        value = start["memory"][side][field]
                        if value is None:
                            missing[peer, side, field] += 1
                        else:
                            values[peer, side, field].append(value)
                    for field, value in fields.items():
                        values[peer, side, field].append(value)
                for field in pair["rust"]:
                    ratio = pair["rust"][field] / pair[peer][field]
                    ratios[peer, field][seed].append(ratio)
                    if field == "train":
                        cells[peer, task].append(ratio)
                        cells[peer, run].append(ratio)
    print("missing", dict(missing), "policy differences", moves)
    if published:
        finite = [n for n in crossovers if n is not None]
        print(phase, "fits to catch warm JAX", len(finite), "of", len(crossovers))
        if finite:
            print("min, median, max", min(finite), median(finite), max(finite))
    require(len(matched) == SIZE * len(TASKS), "incomplete replay set")
    passed = not moves
    for (peer, field), by_seed in ratios.items():
        require(all(len(rows) == 6 for rows in by_seed.values()), "missing comparisons")
        result = interval([geometric_mean(rows) for rows in by_seed.values()])
        threshold = {
            ("jax", "train"): 0.95,
            ("jax", "train_p95"): 1.15,
            ("reference", "train"): 0.80,
        }.get((peer, field))
        if threshold is not None:
            passed &= result[2] < threshold
        print(peer, field, *(f"{v:.6g}" for v in result))
    for peer in ("jax", "reference"):
        print(
            peer,
            "cell medians",
            {
                k: round(median(rows), 5)
                for (test, k), rows in cells.items()
                if test == peer
            },
        )
        print(
            peer,
            "max gaps",
            {k: max(rows) for (test, k), rows in checks.items() if test == peer},
        )
        for side in ("rust", peer):
            print(
                peer,
                side,
                {
                    k: round(median(rows), 6)
                    for (test, which, k), rows in values.items()
                    if test == peer and side == which
                },
            )
    print("limits", phase, passed)
    return ratios


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("phase", choices=KEYS)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--key", type=Path)
    source.add_argument("--archive", type=Path)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    key = args.key.read_bytes() if args.key else None
    review(args.directory, key, args.phase, args.fresh, archive=args.archive)
