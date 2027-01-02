"""Review a complete price campaign without invoking workers or reading arrays."""

import argparse
import json
import re
from pathlib import Path

import ledger
import plan as p
from plan import require


def digest(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)


def check_counts(job, entry):
    fields = {"book", "static", "initial", "max", "counts", "answers"}
    require(
        set(entry) == fields and all(digest(entry[k]) for k in fields - {"counts"}),
        "summary fields",
    )
    counts = entry["counts"]
    require(len(counts) == 10, "reference length")
    n, w = job.n, job.w
    for row in counts:
        require(
            len(row) == 6 and all(type(x) is int and 0 <= x <= n * w for x in row),
            "invalid work",
        )
        k, d, full, ancestors, lost, one = row
        require(one <= lost <= d - full, "inconsistent fallbacks")
        if job.feed in p.SPARSE:
            affected = n if job.feed != "cluster" else (n + w - 1) // w
            complete = n // w if job.feed == "cluster" else 0
            require((k, d, full) == (n, affected, complete), "changed rows")
            if job.feed == "cluster":
                start = w
                end = w + (n % w) - 1
                count = full * (w - 1)
                touched = set()
                while end >= start and end > 1:
                    start = max(1, start // 2)
                    end //= 2
                    touched.update(range(start, end + 1))
                require(ancestors == count + len(touched), "cluster work")
            else:
                require(
                    n * (w.bit_length() - 1) <= ancestors <= n * (w - 1).bit_length(),
                    "tree depth",
                )
            if job.feed == "raise":
                require(lost == one == n, "stress winner did not fall")
        else:
            target = {
                "repeat": [0] * 6,
                "hold": [0] * 6,
                "hidden": [n, n, 0, 0, 0, 0],
                "refresh": [n * w, n, n, 0, 0, 0],
            }[job.feed]
            require(row == target, "dense counts")


def parse(job, raw, ref):
    lines = raw.splitlines()
    require(len(lines) == 12 and raw.endswith("\n"), "truncated clocks")

    def take(i, tag, count):
        name, *entries = lines[i].split("\t")
        require(name == tag and len(entries) == count, "line shape")
        require(
            all(
                re.fullmatch(r"0|[1-9][0-9]{0,19}", x) and int(x) < 1 << 64
                for x in entries
            ),
            "invalid counter",
        )
        return list(map(int, entries))

    timer, gen, prep, state, out, encode = take(0, "setup", 6)
    reference = job.method == "oracle"
    n = job.n
    m = n * job.w
    node = 2 if job.method in p.MAX else 48
    total = 2 * m + 24 * job.reports
    if job.method in p.DELTA:
        total += node * n
    elif job.method in p.INDEXED:
        total += node * 2 * m
    require((state, out) == (0 if reference else total, 24 * job.reports), "workspace")
    calls = []
    for i, count in enumerate(ref["counts"]):
        tick, produce, run, validate, save, *work = take(i + 1, "call", 12)
        require(tick == i and 0 <= validate <= run, "bad service clock")
        require(not reference or validate == 0, "oracle validation")
        require(work == ledger.work(job, count), "work disagrees with oracle")
        calls.append([produce, run, validate, save, *work])
    size, write = take(-1, "save", 2)
    require(size == job.size, "output size")
    return {
        "timer": timer,
        "generation": gen,
        "prepare": prep,
        "storage": state,
        "output": out,
        "initial": encode,
        "write": write,
        "calls": calls,
    }


def check(job, item, reference, previous):
    fields = {"job", "process", "raw", "hash", "audit_ns"}
    is_oracle = job.method == "oracle"
    if is_oracle:
        fields.add("evidence")
    require(
        set(item) == fields and item["job"] == list(job), "missing or reordered jobs"
    )
    proc = item["process"]
    require(
        set(proc) == {"start", "end", "exit", "cpu", "rss", "stdout", "stderr"},
        "process fields",
    )
    require(
        all(
            type(proc[k]) is int and 0 <= proc[k] < 1 << 64
            for k in ("start", "end", "exit", "cpu", "rss")
        ),
        "process counters",
    )
    duration = proc["end"] - proc["start"]
    require(
        proc["start"] >= previous
        and 0 < duration <= p.TIMEOUT * 10**9
        and proc["exit"] == 0,
        "overlap, exit or timeout",
    )
    require(
        0 < proc["rss"] < p.RSS and proc["stderr"] == p.sha(b""),
        "memory or diagnostics",
    )
    require(
        proc["stdout"] == p.sha(item["raw"].encode("ascii")) and digest(item["hash"]),
        "worker identity",
    )
    require(
        type(item["audit_ns"]) is int and 0 < item["audit_ns"] < 1 << 64, "audit clock"
    )
    if is_oracle:
        check_counts(job, item["evidence"])
    else:
        target = (
            reference["evidence"]["max"] if job.method in p.MAX else reference["hash"]
        )
        require(item["hash"] == target, "output or price feed disagreement")
    parsed = parse(job, item["raw"], reference["evidence"])
    clock = sum(parsed[k] for k in ("generation", "prepare", "initial", "write")) + sum(
        c[0] + c[1] + c[3] for c in parsed["calls"]
    )
    require(0 < clock <= duration, "unusable or inconsistent process clock")
    return {**parsed, "proc": proc, "audit_ns": item["audit_ns"]}


def cross(oracle):
    shared = {}

    def common(key, value):
        require(shared.setdefault(key, value) == value, "input pairing changed")

    for job, item in oracle.items():
        ref = item["evidence"]
        case = job[:3]
        common((case, "network"), ref["static"])
        if job.feed != "raise":
            common((case, "quotes"), ref["initial"])
        if job.feed in ("repeat", "hold"):
            common((case, "fixed"), (ref["book"], ref["answers"]))
        if job.feed in ("hidden", "spread"):
            common((case, "spread"), (ref["book"], ref["answers"]))


def inspect(records, lock):
    require(not (records / "failed.json").exists(), "partial run")
    require(
        {f.name for f in records.iterdir()}
        == {"header.json", "jobs.jsonl", "footer.json"},
        "record set",
    )
    header = p.load(records / "header.json")
    footer = p.load(records / "footer.json")
    require(
        set(header) == {"lock", "cpu", "model", "nice", "python", "machine"}
        and header["lock"] == lock,
        "clock identity",
    )
    require(
        header["nice"] == 15 and type(header["cpu"]) is int and header["cpu"] >= 0,
        "host settings",
    )
    require(
        lock["build"]["sources"] == p.verify_sources()
        and lock["build"]["flags"] == p.flags(header["machine"])
        and lock["build"]["machine"] == header["machine"]
        and (lock["development"] or header["machine"] == "aarch64"),
        "invalid source or compiler configuration",
    )
    jobs = p.jobs(lock["development"])
    require(lock["sequence"] == p.sha(p.dump(jobs).encode()), "sequence")
    require(
        set(footer) == {"clock", "journal", "finished"}
        and footer["finished"] == len(jobs),
        "process count",
    )
    require(
        footer["journal"] == p.fingerprint(records / "jobs.jsonl")
        and 0 < footer["clock"] <= p.LIMIT * 10**9,
        "journal or budget",
    )
    refs = {}
    result = {}
    last = 0
    with (records / "jobs.jsonl").open() as f:
        for i, job in enumerate(jobs):
            require(
                json.loads(f.readline()) == {"begin": i, "job": list(job)},
                "missing process",
            )
            item = json.loads(f.readline())
            key = job._replace(method="oracle")
            if job.method == "oracle":
                refs[key] = item
            result[job] = check(job, item, refs[key], last)
            last = item["process"]["end"] + item["audit_ns"]
        require(not f.read() and last <= footer["clock"], "extra jobs or clock count")
    cross(refs)
    return result, refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--lock", type=Path, default=p.LOCK)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lock = p.load(args.lock)
    rows, refs = inspect(args.records, lock)
    import results

    tables = results.analyze(rows, refs, lock["development"])
    if args.out:
        args.out.mkdir()
        for name, text in tables.items():
            (args.out / name).write_bytes(text)
    print(tables["gates.tsv"].decode(), end="")


if __name__ == "__main__":
    main()
