"""Check the declared pair and replay the 32 paired processes without solving."""

import argparse
import json
from pathlib import Path

import decode as d
from capture import ARCH, CHECK, encode, require, schedule, sha, tasks
from readout import summary, table

HERE = Path(__file__).resolve().parent
MACHINE = {"aarch64": (2, 0), "x86_64": (5, 15)}
ROLLUPS = ("cases.tsv", "application.tsv", "decision.tsv")


def listing(folder, paths):
    return "".join(f"{sha((folder / p).read_bytes())}  {p}\n" for p in paths).encode()


def source():
    paths = [
        *sorted(p.name for p in HERE.glob("*.py")),
        "worker.rs",
        "adapter.rs",
        "protocol.md",
        "../menus/protocol.md",
        "../rejoin/oracle.py",
        "../rejoin/record.py",
        "../../../../measurements/runs.patch",
    ]
    return listing(HERE, paths)


def inputs():
    expect = listing(HERE, ["source.sha256", "binaries.json", "commitments.txt"])
    require((HERE / "started.sha256").read_bytes() == expect, "unregistered inputs")
    require((HERE / "source.sha256").read_bytes() == source(), "source changed")
    builds = json.loads((HERE / "binaries.json").read_bytes())
    reveal = (HERE / "reveal.txt").read_text(encoding="ascii")
    keys = "".join(f"{sha(bytes.fromhex(key))}\n" for key in reveal.splitlines())
    require((HERE / "commitments.txt").read_bytes() == keys.encode(), "key commitment")
    return builds["binaries"], reveal


def canonical(line):
    row = json.loads(line)
    require(encode(row) == line, "unexpected encoding or repeated keys")
    return row


def host(arch, builds, reveal, raw):
    lines = iter(raw.splitlines(keepends=True))
    h = canonical(next(lines, b""))
    require(h["architecture"] == arch, "machine")
    require(
        h["binaries"] == builds[arch] and len(set(h["binaries"].values())) == 2,
        "binary",
    )
    require((h["cpu"], h["nice"]) == MACHINE[arch], "affinity and priority")
    require(
        h["resolution_ns"] > 0 and all(h[k] for k in ("python", "kernel", "loader")),
        "clock and runtime",
    )
    cases = iter(schedule(reveal))
    records = {}
    wall = cpu = measured = high = checks = previous = 0
    for order, args in tasks(reveal):
        role, command, stamp, elapsed, used, rss, body = canonical(next(lines, b""))
        require((role, command) == (order, args), "scheduled arguments")
        require(
            all(type(i) is int and i > 0 for i in (stamp, elapsed, used, rss))
            and stamp > previous
            and rss >= high,
            "process clocks",
        )
        previous = stamp
        high = rss
        cpu += used
        wall += elapsed
        if command == ["--check"]:
            require(body == CHECK, "correctness call")
            checks += elapsed
            continue
        name, side, seed, timing = next(cases)
        trial = d.parse(body.encode("ascii"), seed, timing, side)
        require(0 < trial.total_ns() <= elapsed, "nested clocks")
        measured += trial.total_ns()
        records[name, side] = trial
    require(next(lines, None) is None, "extra process")
    details = (wall, cpu, checks, measured, high, h["resolution_ns"])
    return records, summary(records), details


def transfer(hosts):
    rows = []
    left, right = (hosts[arch] for arch in ARCH)
    for p in d.PANELS:
        a, b = left[p, "ab"], right[p, "ab"]
        require(
            (a.labels, a.waves, a.missing, a.roots)
            == (b.labels, b.waves, b.missing, b.roots),
            "cross-host inputs and live actions",
        )
        for key in d.GRID:
            x, y = a.trials[key], b.trials[key]
            require(x.words == y.words, "cross-host length")
            if x.report != y.report:
                rows.append((p, *key, x.report, y.report))
    return table("panel case budget aarch64 x86_64", rows)


def evaluate(records, builds, reveal):
    data = {}
    hosts = {}
    runtimes = []
    fingerprints = []
    for arch in ARCH:
        panels, groups, runtime = host(
            arch, builds, reveal, (records / f"{arch}.jsonl").read_bytes()
        )
        hosts[arch] = panels
        runtimes.append((arch, *runtime))
        for name, body in sorted(groups.items()):
            if name in ROLLUPS:
                data[f"{arch}-{name}"] = body
            else:
                fingerprints.append((arch, name, len(body), sha(body)))
        if "work.tsv" in data:
            require(data["work.tsv"] == groups["work.tsv"], "work changed across hosts")
        data["work.tsv"] = groups["work.tsv"]
    data["different.tsv"] = transfer(hosts)
    data["derived.tsv"] = table("machine report bytes sha256", fingerprints)
    data["cost.tsv"] = table(
        "machine elapsed_ns cpu_us preflight_ns timed_ns peak_kib resolution_ns",
        runtimes,
    )
    return data


def review(records, output=None):
    expected = sorted(f"{arch}.jsonl" for arch in ARCH)
    require(sorted(p.name for p in records.iterdir()) == expected, "two host records")
    builds, reveal = inputs()
    if output is None:
        require(
            listing(records, expected) == (HERE / "records.sha256").read_bytes(),
            "record digest",
        )
    data = evaluate(records, builds, reveal)
    if output is None:
        target = HERE / "tables"
        require({p.name for p in target.iterdir()} == set(data), "table inventory")
        for k, v in data.items():
            require((target / k).read_bytes() == v, f"changed {k}")
    else:
        output.mkdir(parents=True)
        for k, v in data.items():
            (output / k).write_bytes(v)
    print("Verified both CPU pairs, every trajectory and all timed calls.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--output", type=Path, help="write derived tables to a new folder")
    opt = cli.parse_args()
    review(opt.records, opt.output)
