"""Check the A16 page experiment from its per-process snapshots and guard trace."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[4] / "docs/performance/burn/profiling/a16-pool"
sys.path.insert(0, str(HERE.parent / "workspace"))
from export import PHASES, counters, gap, publish
from study import MEMORY, STANDARD, TASKS, digest, records

MIB = 1 << 20
PATCHES = ("guard-probe", "control-2m", "guard-spill")
ARMS = ("baseline", "score", *PATCHES)
CASES = {
    **{task: MEMORY[task] for task in TASKS},
    "tiny": {
        "batch": 1,
        "hidden": 33,
        "steps": 1,
        "method": "dqn",
        "seed": 9107,
        "sync": 7,
    },
    "irregular": {"batch": 128, "hidden": 127, "steps": 32, "sync": 7, "seed": 9109},
    "rolling": MEMORY["rolling"] | {"seed": 9111},
    "resident": MEMORY["resident"],
    "eager": MEMORY["eager"],
    "wide": {
        "task": "cliff",
        "batch": 257,
        "hidden": 383,
        "steps": 12,
        "sync": 5,
        "seed": 9121,
    },
    "groups": MEMORY["rolling"]
    | {"task": "cliff", "batch": 193, "hidden": 257, "sync": 9, "seed": 9127},
    "straddle": {
        "task": "inventory",
        "batch": 497,
        "hidden": 511,
        "steps": 9,
        "sync": 3,
        "seed": 9133,
    },
}
TRACE = re.compile(
    r"sliced_pool=(\d+) page_size=(\d+) pages=(\d+) guarded=(\d+) live=(\d+) padding=(\d+) allocations=(\d+)"
)


def certificates(folder):
    binaries = records(folder / "binaries.sha256", base=True)
    sources = records(folder / "sources.sha256")
    package = records(folder / "pool.sha256")
    if len({binaries["q-" + key] for key in ARMS}) != len(ARMS):
        raise ValueError("unexpected duplicate binary")
    for arm in ARMS:
        binary = folder / ("q-" + arm)
        if binary.is_file() and digest(binary) != binaries[binary.name]:
            raise ValueError(f"binary identity mismatch for {arm}")
    locks = set()
    for key in PATCHES:
        path = f"pool-review/{key}.patch"
        if not sources[path] == package[path] == digest(HERE / (key + ".patch")):
            raise ValueError(f"wrong patch for {key}")
        locks.add(sources[f"test-{key}/Cargo.lock"])
    if len(locks) != 1:
        raise ValueError("dependency locks differ")
    return binaries, locks.pop()


def snapshot(sample, free):
    usage = counters(sample, free)
    # The large-allocation arena can also expose Sliced pools with 2 MiB pages.
    # Only the metadata pools accept at most 64 KiB in this configuration.
    small = {}
    for stream in sample["report"]["streams"]:
        for pool in stream["pools"]["dynamic"]:
            sliced = pool["kind"].get("Sliced")
            if not sliced or sliced["max_slice_size"] != 65536:
                continue
            size = sliced["page_size"]
            if (
                size not in (2 * MIB, 8 * MIB)
                or size in small
                or pool["pages"] * size != pool["usage"]["bytes_reserved"]
            ):
                raise ValueError("unexpected small-pool layout")
            small[size] = pool
    usage["pages_8m"] = small.get(8 * MIB, {}).get("pages", 0)
    usage["pages_2m"] = small.get(2 * MIB, {}).get("pages", 0)
    return usage, small


def trace(record, small):
    if set(small) != {8 * MIB}:
        raise ValueError("expected the original metadata size")
    (size,) = small
    pool = small[size]
    u = pool["usage"]
    matched = TRACE.fullmatch(record)
    if not matched:
        raise ValueError("invalid guard record")
    key, capacity, pages, guards, live, padding, allocs = map(int, matched.groups())
    if (key, capacity, pages, live, padding, allocs) != (
        1,
        size,
        pool["pages"],
        u["bytes_in_use"],
        u["bytes_padding"],
        u["number_allocs"],
    ) or guards > pages:
        raise ValueError("guard sample does not match the GPU pool")
    return {
        "pages": pages,
        "guarded": guards,
        "live_bytes": live,
        "padding_bytes": padding,
        "allocations": allocs,
    }


def tables(folder):
    binaries, lock = certificates(folder)
    rows, guards = [], []
    for case, variant in CASES.items():
        spec = STANDARD | variant
        path = folder / case
        expected = None
        series = {}
        probe = (path / "guard-probe.err").read_text().splitlines()
        if len(probe) != len(PHASES):
            raise ValueError(f"incomplete guard trace in {case}")
        for arm in ARMS:
            source = path / (arm + ".json")
            raw = json.loads(source.read_bytes())
            samples = raw["samples"]
            if raw["spec"] != spec or [x["phase"] for x in samples] != PHASES:
                raise ValueError(f"spec or phase mismatch in {case}/{arm}")
            if len({s["device_total_bytes"] for s in samples}) != 1:
                raise ValueError("GPU changed")
            expected = expected or raw["weights"]
            out = {
                "case": case,
                "arm": arm,
                "input_sha256": digest(source),
                "executable_sha256": binaries["q-" + arm],
                "local_lock_sha256": lock if arm in PATCHES else "",
                "guard_trace_sha256": digest(path / "guard-probe.err")
                if arm == "guard-probe"
                else "",
            }
            for target in ("online", "target"):
                out["max_abs_" + target] = gap(expected[target], raw["weights"][target])
            series[arm] = {}
            for i, s in enumerate(samples):
                phase = s["phase"]
                usage, small = snapshot(s, samples[0]["device_free_bytes"])
                series[arm][phase] = usage
                if arm == "guard-probe":
                    guards.append(
                        {"case": case, "phase": phase} | trace(probe[i], small)
                    )
                if phase in ("repeated", "retained"):
                    for k in (
                        "live_bytes",
                        "reserved_bytes",
                        "device_delta_bytes",
                        "adaptive_reserved_bytes",
                        "pages_8m",
                        "pages_2m",
                    ):
                        out[phase + "_" + k] = usage[k]
            rows.append(out)
        for phase, row in zip(PHASES, guards[-len(PHASES) :], strict=True):
            score = series["score"][phase]
            if any(
                v != series["guard-probe"][phase][k]
                for k, v in score.items()
                if k != "device_delta_bytes"
            ):
                raise ValueError(f"probe changed allocator counters in {case}/{phase}")
            row["old_adaptive_bytes"] = series["baseline"][phase][
                "adaptive_reserved_bytes"
            ]
            row["score_adaptive_bytes"] = score["adaptive_reserved_bytes"]
            row["fixed_pages"] = series["control-2m"][phase]["pages_2m"]
            row["spill_primary_pages"] = series["guard-spill"][phase]["pages_8m"]
            row["spill_secondary_pages"] = series["guard-spill"][phase]["pages_2m"]
    return {"memory.csv": rows, "guards.csv": guards}


CPU = {"original": None, "control": "control-2m", "candidate": "guard-spill"}


def burst(folder):
    rows = []
    for arm in CPU:
        raw = (folder / f"{arm}-threshold.log").read_text()
        text = raw.split("::full_two_mib_burst_", 1)[1]
        test = text.split("::recording_waits_", 1)[0]
        result = re.findall(
            r"test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed;", text
        )
        if len(result) != 2 or result[0] != ("4", "0"):
            raise ValueError("missing guarded-page tests")
        if arm == "control":
            failed = set(
                re.findall(
                    r"^    memory_management::memory_manage::tests::(\w+)$",
                    text,
                    re.MULTILINE,
                )
            )
            rerun = (folder / "control-accounting.log").read_text()
            if (
                failed
                != {
                    "alloc_reuses_storage",
                    "alloc_two_chunks_on_one_page",
                    "allocs_on_correct_page",
                    "test_memory_usage",
                }
                or "test result: ok. 141 passed; 0 failed;" not in rerun
            ):
                raise ValueError("unexpected fixed-page control failures")
        seen, states = {}, []
        for values in TRACE.findall(test):
            key, size, pages, guards, live, pad, count = map(int, values)
            if (
                size != (2 * MIB if key == 66 or arm == "control" else 8 * MIB)
                or key in seen
                or guards > pages
                or pad
                or live != count * 65536
            ):
                raise ValueError("invalid CPU trace")
            seen[key] = (pages * size, guards, count)
            if key != 1:
                continue
            if set(seen) != ({1, 66} if arm == "candidate" else {1}):
                raise ValueError("wrong CPU pool layout")
            current = tuple(map(sum, zip(*seen.values(), strict=True)))
            if not states or states[-1] != current:
                states.append(current)
            seen.clear()
        if seen or [s[1:] for s in states] != [(1, 33), (1, 34), (1, 32), (0, 0)]:
            raise ValueError("missing CPU snapshot")
        full, extra, reused, dropped = [s[0] for s in states]
        # Forbidden succeeds exactly when the second page has space.
        primary_size = 2 * MIB if arm == "control" else 8 * MIB
        accepted = full - primary_size > 2 * MIB
        if accepted != (extra == full) or reused != full or dropped != 0:
            raise ValueError("inconsistent threshold result")
        rows.append(
            {
                "variant": arm,
                "lib_pass": result[-1][0],
                "lib_fail": result[-1][1],
                "held32_mib": full // MIB,
                "forbidden33_accepted": int(accepted),
                "addonly33_mib": extra // MIB,
                "after_release_and_cleanup_mib": reused // MIB,
                "after_drop_all_mib": dropped // MIB,
            }
        )
    return {"cpu.csv": rows}


def compact(folder):
    """Reconcile the public probe rows and capacity summaries without raw JSON."""

    def rows(name):
        with (folder / name).open() as stream:
            return list(csv.DictReader(stream))

    observations = iter(rows("memory.csv"))
    guards = iter(rows("guards.csv"))
    for case in CASES:
        arms = {}
        for arm in ARMS:
            rec = next(observations)
            if (rec["case"], rec["arm"]) != (case, arm):
                raise ValueError(f"wrong snapshot for {case}/{arm}")
            arms[arm] = rec
        for phase in PHASES:
            snap = next(guards)
            if (snap["case"], snap["phase"]) != (case, phase):
                raise ValueError(f"wrong trace for {case}/{phase}")
            count = int(snap["pages"])
            if (
                not 0 <= int(snap["guarded"]) <= count
                or int(snap["live_bytes"]) + int(snap["padding_bytes"])
                > 8 * MIB * count
            ):
                raise ValueError(f"impossible trace for {case}/{phase}")
            if phase not in ("repeated", "retained"):
                continue
            for key, big, small in (
                ("score", count, 0),
                ("guard-probe", count, 0),
                ("control-2m", 0, snap["fixed_pages"]),
                (
                    "guard-spill",
                    snap["spill_primary_pages"],
                    snap["spill_secondary_pages"],
                ),
            ):
                r = arms[key]
                if (r[phase + "_pages_8m"], r[phase + "_pages_2m"]) != (
                    str(big),
                    str(small),
                ):
                    raise ValueError(f"metadata page mismatch for {case}/{phase}/{key}")
            for key, field in (
                ("baseline", "old_adaptive_bytes"),
                ("score", "score_adaptive_bytes"),
            ):
                if arms[key][phase + "_adaptive_reserved_bytes"] != snap[field]:
                    raise ValueError(f"adaptive pool mismatch for {case}/{phase}/{key}")
    if next(observations, None) or next(guards, None):
        raise ValueError("unexpected snapshot rows")
    print("Probe records and published pool capacities agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--dest", type=Path, default=DOCS)
    parser.add_argument("--cpu", action="store_true", help="read CPU threshold logs")
    args = parser.parse_args()
    if args.folder:
        publish((burst if args.cpu else tables)(args.folder), args.write, args.dest)
    elif args.cpu or args.write:
        parser.error("raw logs required")
    if not args.cpu:
        compact(args.dest)
