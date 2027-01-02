"""Audit a complete screen offline and derive descriptive comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

import decode
import panels as p
import results
from panels import require


def validate_record(job, item, previous):
    require(
        set(item) == {"job", "raw", "files", "process"} and item["job"] == list(job),
        "unexpected or reordered job",
    )
    process = item["process"]
    require(
        set(process)
        == {
            "start_ns",
            "end_ns",
            "exit",
            "rss_kib",
            "cpu_ns",
            "stderr_sha256",
            "stdout_sha256",
        },
        "process fields",
    )
    for key in ("start_ns", "end_ns", "exit", "rss_kib", "cpu_ns"):
        require(
            type(process[key]) is int and 0 <= process[key] < 2**64,
            "invalid process counters",
        )
    duration = process["end_ns"] - process["start_ns"]
    require(
        previous <= process["start_ns"] and 0 < duration <= p.TIMEOUT * 10**9,
        "overlap or timeout",
    )
    require(
        process["exit"] == 0 and 0 < process["rss_kib"] < 2 * p.GIB // 1024,
        "exit or process memory",
    )
    require(
        process["stderr_sha256"] == hashlib.sha256(b"").hexdigest(),
        "unexpected diagnostics",
    )
    require(
        process["stdout_sha256"] == hashlib.sha256(item["raw"].encode()).hexdigest(),
        "transcript digest",
    )
    fields = decode.parse(job, item["raw"])
    t = fields["timing"]
    accounted = sum(
        t[k]
        for k in (
            "setup_ns",
            "all_services_ns",
            "copies_ns",
            "checks_ns",
            "reset_ns",
            "audit_ns",
        )
    )
    require(0 < accounted <= duration, "process duration excludes costs")
    decode.check_files(job, fields["work"], item["files"])
    return {**fields, "process": process, "files": item["files"]}


def cross(rows, *, partial=False):
    common = {}

    def same(group, value):
        require(common.setdefault(group, value) == value, f"mismatch in {group}")

    for job, data in rows.items():
        shape = job[:-1]
        geometry = job[:-2]
        method = job.method
        family = job.method[-2:] if job.method in p.GPU else "cpu"
        files = data["files"]
        same((*shape, "input"), files["input.bin"]["sha256"])
        same((*shape, "layers"), data["work"]["layers"])
        for kind, d in files.items():
            if kind == "input.bin":
                continue
            digest = d["sha256"]
            same((*shape, kind, family), digest)
            if kind == "max.root" and family != "32":
                same((*shape, kind, "exact"), digest)
            if job.variant == "split" or job.variant == "base":
                same((*geometry, kind, method, "split"), digest)
            if job.variant in ("base", "shift") and kind.startswith(
                ("max.", "direct.")
            ):
                same((*geometry, kind, method, "prior"), digest)
        base = job._replace(variant="base")
        if job.variant != "base" and (not partial or base in rows):
            ref = rows[base]
            require(
                ref["files"]["input.bin"]["sha256"] != files["input.bin"]["sha256"],
                "ineffective control",
            )
            for key in ("states", "slots", "outcomes", "actions", "branches"):
                require(
                    data["work"][key] == ref["work"][key], "work changed under control"
                )
        for role, stats in data["stats"].items():
            same((*shape, role, family, "stats"), stats)


def inspect(records, lock):
    require(
        not (records / "failed.json").exists(),
        "incomplete screen with a recorded failure",
    )
    expected = {"header.json", "jobs.jsonl", "footer.json"}
    require({x.name for x in records.iterdir()} == expected, "missing or extra records")
    header = p.load(records / "header.json")
    require(
        set(header) == {"machine", "lock", "limits"}
        and header["limits"] == [p.LIMIT, p.TIMEOUT, 2 * p.GIB, 3 * p.GIB],
        "limits",
    )
    require(header["lock"] == lock, "binary or source identity")
    require(lock["sources"] == p.sources(), "source drift")
    require(
        lock["plan"] == hashlib.sha256(p.dump(p.jobs()).encode()).hexdigest(),
        "plan drift",
    )
    machine = header["machine"]
    require(
        set(machine)
        == {
            "machine",
            "cpu",
            "cpu_index",
            "monitor_index",
            "nice",
            "gpu",
            "python",
            "shared_cache",
            "cache_disabled",
        },
        "machine fields",
    )
    require(
        machine["shared_cache"] is True and machine["cache_disabled"] is False,
        "cache control",
    )
    require(
        all(
            type(machine[k]) is int and machine[k] >= 0
            for k in ("cpu_index", "monitor_index")
        )
        and machine["cpu_index"] != machine["monitor_index"],
        "host affinity",
    )
    footer = p.load(records / "footer.json")
    require(
        set(footer) == {"jobs_sha256", "elapsed_ns", "samples", "finished"}, "footer"
    )
    require(footer["jobs_sha256"] == p.sha(records / "jobs.jsonl"), "journal digest")
    require(0 < footer["elapsed_ns"] <= p.LIMIT * 10**9, "campaign deadline")
    require(
        footer["finished"] == lock["processes"] == len(p.jobs()) == 446, "process count"
    )
    require(footer["samples"], "no device readings")
    prev = -1
    for elapsed, memory, util in footer["samples"]:
        require(
            prev <= elapsed <= footer["elapsed_ns"]
            and 0 <= memory < 3072
            and 0 <= util <= 100,
            "invalid device log",
        )
        prev = elapsed
    rows = {}
    previous = 0
    with (records / "jobs.jsonl").open() as f:
        for i, job in enumerate(p.jobs()):
            require(
                json.loads(f.readline()) == {"begin": i, "job": list(job)},
                "job launch sequence",
            )
            item = json.loads(f.readline())
            rows[job] = validate_record(job, item, previous)
            previous = item["process"]["end_ns"] + sum(
                v["hash_ns"] for v in item["files"].values()
            )
        require(
            not f.read() and previous <= footer["elapsed_ns"],
            "extra jobs or truncated clock",
        )
    cross(rows)
    return rows


def verify_rebuilt(rows, ordinal, folder):
    """Compare regenerated canonical arrays without reusing any recorded clocks."""
    require(0 <= ordinal < len(rows), "unknown process index")
    job = list(rows)[ordinal]
    row = rows[job]
    for name, info in row["files"].items():
        path = folder / name
        require(
            path.stat().st_size == info["size"] and p.sha(path) == info["sha256"],
            f"mismatch in {name}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=p.LOCK)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--rebuilt", type=Path)
    args = parser.parse_args()
    require(
        (args.index is None) == (args.rebuilt is None), "use --index with --rebuilt"
    )
    rows = inspect(args.records, p.load(args.lock))
    if args.rebuilt is not None:
        verify_rebuilt(rows, args.index, args.rebuilt)
    tables = results.analyze(rows)
    if args.out:
        args.out.mkdir(exist_ok=False)
        for name, data in tables.items():
            (args.out / name).write_bytes(data)
    print(tables["gates.tsv"].decode(), end="")


if __name__ == "__main__":
    main()
