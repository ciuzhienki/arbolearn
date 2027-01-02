"""Reconstruct all process work and the registered stopping decision from the journal."""

import argparse
import csv
import io
import json
from pathlib import Path

import audit
import schedule as s
from schedule import base as p
from schedule import require


def stages(lock):
    dev = set(lock["sequence"]) == {"dev"}
    plans = {name: s.jobs(name) for name in (["dev"] if dev else ["a", "b"])}
    require(
        lock["sequence"] == {k: p.sha(p.dump(v).encode()) for k, v in plans.items()},
        "job sequence",
    )
    return plans


def inspect(records, lock, plans):
    require(not (records / "failed.json").exists(), "explicit failure")
    expected = {"header.json", "footer.json", "jobs.jsonl"}
    if "dev" not in plans:
        expected |= {"native", "guest"}
    require(
        {x.name for x in records.iterdir()} == expected,
        "partial or unexpected records",
    )
    header = p.load(records / "header.json")
    footer = p.load(records / "footer.json")
    require(
        set(header) == {"host", "lock", "cpu", "nice"} and header["lock"] == lock,
        "registration",
    )
    host = header["host"]
    require(
        set(host) == {"machine", "model", "python"}
        and header["nice"] == 15
        and type(header["cpu"]) is int
        and header["cpu"] >= 0,
        "machine fields",
    )
    worker = lock["worker"]
    require(
        worker["machine"] == host["machine"]
        and worker["flags"] == p.flags(host["machine"])
        and audit.digest(worker["binary"]),
        "binary configuration",
    )
    if "dev" not in plans:
        require(
            host["machine"] == "aarch64" and host["model"] == "0xd0c",
            "unexpected architecture",
        )
    require(
        set(footer) == {"finished", "clock", "journal"}
        and footer["journal"] == p.fingerprint(records / "jobs.jsonl"),
        "journal check",
    )
    data = {}
    completed = 0
    wall = 0
    with (records / "jobs.jsonl").open() as file:
        for stage, jobs in plans.items():
            top = json.loads(file.readline())
            require(
                set(top) == {"stage", "offset"}
                and top["stage"] == stage
                and type(top["offset"]) is int
                and top["offset"] >= wall,
                "stage start",
            )
            rows = {}
            refs = {}
            previous = 0
            for job in jobs:
                require(
                    json.loads(file.readline())
                    == {"index": completed, "job": list(job)},
                    "job start",
                )
                item = json.loads(file.readline())
                rows[job] = audit.proof(job, item, refs, previous)
                if stage == "dev":
                    require(rows[job]["timer"] > 0, "development calibration")
                previous = item["audit_start"] + item["audit"]
                completed += 1
            require(len(rows) == len(jobs), "duplicate job")
            outcomes = (
                {}
                if stage == "dev"
                else {c: audit.verdict(rows, c) for c in s.CONTRACTS}
            )
            end = json.loads(file.readline())
            action = "done"
            if stage == "a":
                action = "b" if "pass" in outcomes.values() else "not_attempted"
            require(
                set(end) == {"elapsed", "outcomes", "next"}
                and end["next"] == action
                and end["outcomes"] == outcomes,
                "stage decision",
            )
            elapsed = end["elapsed"]
            require(
                type(elapsed) is int and previous <= elapsed <= p.LIMIT * 10**9,
                "stage budget",
            )
            wall = top["offset"] + elapsed
            data[stage] = rows
            if "pass" not in outcomes.values():
                break
        require(
            not file.read()
            and footer["clock"] >= wall
            and footer["finished"] == completed,
            "unplanned jobs or stop",
        )
    return data


def preflight(book, native, guest, assembly):
    require(audit.digest(assembly), "assembly identity")
    result = {"assembly": assembly, "arm_binary": book["worker"]["binary"]}
    samples = []
    timers = []
    for name, folder in (("x86_64", native), ("aarch64", guest)):
        header = p.load(folder / "header.json")
        lock = header["lock"]
        require(
            lock["sources"] == book["sources"]
            and lock["worker"]["sources"] == book["worker"]["sources"]
            and lock["worker"]["machine"] == name
            and set(lock["sequence"]) == {"dev"},
            "preflight configuration",
        )
        if name == "aarch64":
            require(
                lock["worker"] == book["worker"] and header["host"]["model"] == "0xd0c",
                "wrong campaign core or binary",
            )
        rows = inspect(folder, lock, stages(lock))["dev"]
        timers.extend(v["timer"] for v in rows.values())
        expected = []
        with (folder / "jobs.jsonl").open() as stream:
            for record in map(json.loads, stream):
                if "raw" in record:
                    expected.append(
                        (record["job"], record["hash"], record.get("evidence"))
                    )
        samples.append(expected)
        result[name] = {
            f: p.fingerprint(folder / f)
            for f in ("header.json", "jobs.jsonl", "footer.json")
        }
    require(
        samples[0] == samples[1] and len(samples[0]) == 90, "architecture disagreement"
    )
    return {**result, "pairs": len(samples[0]), "minimum_timer": min(timers)}


def table(rows):
    out = io.StringIO()
    writer = csv.DictWriter(
        out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def divide(x, y):
    return x / y if x and y else ""


def tables(data):
    records = []
    services = []
    gates = []
    passed = set()
    for stage, rows in data.items():
        for job, entry in rows.items():
            records.append({"stage": stage, **job._asdict(), **entry})
        for job, ref, ratio in audit.paired(rows):
            values = {m: rows[job._replace(method=m)] for m in s.METHODS}
            current = values["changes"]
            baseline = values[ref]
            services.append(
                {
                    "stage": stage,
                    "key": job.seed,
                    "task": job.task,
                    "feed": job.feed,
                    "contract": job.contract,
                    **{m + "_ns": v["steady"] for m, v in values.items()},
                    "against": ref,
                    "ratio": float(ratio) if ratio is not None else "",
                    "validated_ratio": divide(
                        current["validated"], baseline["validated"]
                    ),
                    "first_ratio": divide(current["first"], baseline["first"]),
                    "ten_ratio": divide(current["ten"], baseline["ten"]),
                    "patched": current["patch"],
                    "restarted": current["lost"],
                }
            )
        if stage == "dev":
            gates.append({"stage": "dev", "outcome": "development_only"})
            continue
        for contract in s.CONTRACTS:
            outcome = audit.verdict(rows, contract)
            if stage == "a" and outcome == "pass":
                passed.add(contract)
            ratios = {}
            for feed in ("single", "dense"):
                points = [
                    r
                    for j, _, r in audit.paired(rows)
                    if j.contract == contract and j.feed == feed
                ]
                require(len(points) == 6, "missing key")
                ratios[feed + "_unresolved"] = points.count(None)
                ratios[feed + "_worst"] = max(
                    (float(v) for v in points if v is not None), default=""
                )
            gates.append(
                {
                    "stage": stage,
                    "contract": contract,
                    "outcome": outcome,
                    **ratios,
                    "candidate": int(
                        stage == "b" and contract in passed and outcome == "pass"
                    ),
                }
            )
    if "a" in data and "b" not in data:
        for c in s.CONTRACTS:
            gates.append(
                {
                    "stage": "b",
                    "contract": c,
                    "outcome": "not_attempted",
                    "candidate": 0,
                }
            )
    return {
        f"{k}.tsv": table(v)
        for k, v in (("matrix", records), ("services", services), ("gates", gates))
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--lock", type=Path, default=s.LOCK)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    lock = p.load(a.lock)
    require(
        lock["sources"] == s.sources()
        and lock["worker"]["sources"] == s.stage_digest(),
        "changed source",
    )
    if set(lock["sequence"]) != {"dev"}:
        proof = lock["preflight"]
        require(
            proof
            == preflight(
                lock, a.records / "native", a.records / "guest", proof["assembly"]
            ),
            "preflight drift",
        )
    else:
        require(not a.check, "cannot confirm a campaign from development")
    result = tables(inspect(a.records, lock, stages(lock)))
    if a.out:
        a.out.mkdir()
    for name, content in result.items():
        if a.out:
            (a.out / name).write_bytes(content)
        if a.check and name != "matrix.tsv":
            require((s.HERE / name).read_bytes() == content, "compact table changed")
    print(result["gates.tsv"].decode(), end="")


if __name__ == "__main__":
    main()
