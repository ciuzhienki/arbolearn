"""Verify a complete menu trial without Rust, a device, or a training run."""

import argparse
import gzip
import math
from pathlib import Path

import build
import capture
import cases as c
import results


def history(folder, info, jobs):
    c.require(
        set(info) == {"checks", "jobs", "elapsed_ns", "host", "source", "build"},
        "runtime fields",
    )
    capture.verify_build(info["build"])
    host = info["host"]
    c.require(
        set(host)
        == {
            "architecture",
            "processor",
            "python",
            "os",
            "logical_cpu",
            "nice",
            "load_start",
            "load_end",
        }
        and all(
            isinstance(host[k], str)
            and host[k]
            and not any(x in host[k] for x in "/\\\r\n")
            for k in ("architecture", "processor", "python", "os")
        )
        and type(host["logical_cpu"]) is int
        and host["logical_cpu"] >= 0
        and type(host["nice"]) is int
        and -20 <= host["nice"] <= 19
        and all(
            math.isfinite(host[k]) and host[k] >= 0 for k in ("load_start", "load_end")
        ),
        "host metadata",
    )
    c.require(type(info["elapsed_ns"]) is int and info["elapsed_ns"] > 0, "duration")
    end = 0

    def process(item, pair, request, raw, panel=None):
        nonlocal end
        expected = {"start", "end", "cpu_ns", "pair", "request", "output"}
        if panel:
            expected.add("panel")
            c.require(item["panel"] == panel, "panel order")
        c.require(
            set(item) == expected
            and item["pair"] == pair
            and item["request"] == c.sha(request)
            and item["output"] == c.sha(raw),
            "job identity",
        )
        c.require(
            all(type(item[k]) is int for k in ("start", "end", "cpu_ns"))
            and end <= item["start"] < item["end"] <= info["elapsed_ns"]
            and item["cpu_ns"] > 0,
            "overlap or missing clock",
        )
        end = item["end"]

    for pair, item in zip(c.ORDERS, info["checks"], strict=True):
        process(item, pair, b"", capture.CHECK)
    payload = {}
    for ((panel, pair), cells), item in zip(jobs.items(), info["jobs"], strict=True):
        raw = gzip.decompress((folder / f"{panel}-{pair}.txt.gz").read_bytes())
        process(item, pair, c.request(cells), raw, panel)
        payload[panel, pair] = raw
        ns = sum(sum(map(int, row.split()[9:])) for row in raw.splitlines())
        c.require(
            ns <= item["end"] - item["start"], "nested times exceed process wall time"
        )
    return payload


def timing(meta):
    rows = []
    for item in meta["checks"] + meta["jobs"]:
        wall = item["end"] - item["start"]
        cpu = item["cpu_ns"]
        rows.append(
            (item.get("panel", "check"), item["pair"], wall, cpu, results.F(cpu, wall))
        )
    return results.table("panel order wall_ns cpu_ns cpu_per_wall", rows)


def review(folder, fresh=False):
    c.require(folder.is_dir(), "missing menu records")
    c.checked(c.HERE / "source.sha256", c.sources())
    keys = c.load(c.HERE / "reveals.json")
    c.require(c.commitment(keys) == c.load(c.HERE / "commitments.json"), "key mismatch")
    jobs = c.derive(keys)
    names = {f"{panel}-{pair}.txt.gz" for panel, pair in jobs}
    names.add("runtime.json")
    files = list(folder.iterdir())
    c.require(
        {p.name for p in files} == names
        and all(f.is_file() and not f.is_symlink() for f in files),
        "missing or unexpected menu record",
    )
    meta = c.load(folder / "runtime.json")
    c.require(
        meta["source"] == build.digest(c.HERE / "source.sha256"), "source identity"
    )
    if not fresh:
        c.require(
            c.load(c.HERE / "started.json") == capture.stamp(), "attempt identity"
        )
        c.checked(c.HERE / "records.sha256", c.w.listing(folder, files))
        c.require(meta["build"] == c.load(c.HERE / "binaries.json"), "build identity")
    tables = results.analyze(keys, history(folder, meta, jobs))
    if fresh:
        c.checked(c.HERE / "checks.tsv", tables["checks.tsv"])
    tables["runtime.tsv"] = timing(meta)
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", required=True, type=Path)
    cli.add_argument("--fresh", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    c.require(not args.fresh or args.out, "fresh runs require --out")
    tables = review(args.records, args.fresh)
    if args.out:
        args.out.mkdir(parents=True)
        for name, data in tables.items():
            (args.out / name).write_bytes(data)
    else:
        for name, data in tables.items():
            c.checked(c.HERE / name, data)
    print(tables["decision.tsv"].decode().strip())
