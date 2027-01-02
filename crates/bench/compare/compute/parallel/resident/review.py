"""Check the session and rebuild every resident study table without a GPU."""

import argparse
import math
import sys
from fractions import Fraction
from pathlib import Path
from statistics import mean

import amend
import check
import decisions
import order
import ratios
import study as s
from study import HERE, require


def fields(text):
    values = list(map(float, text.split(",")))
    require(
        len(values) == 4
        and all(math.isfinite(x) and x >= 0 for x in values)
        and values[0] <= 100,
        "invalid board sample",
    )
    return values


def resources(folder, meta, ready, records, job):
    lines = (folder / "gpu.csv").read_bytes().splitlines(keepends=True)
    truncated = bool(lines and not lines[-1].endswith(b"\n"))
    samples = [fields(v.decode("ascii")) for v in (lines[:-1] if truncated else lines)]
    require(samples, "empty GPU log")
    util, mem, power, clock = zip(*samples, strict=True)
    user, system, rss = (folder / "cpu.txt").read_text().split()
    cpu = float(user) + float(system)
    require(math.isfinite(cpu) and cpu >= 0 and int(rss) > 0, "invalid host usage")
    return {
        "process": job,
        "requests": len(records),
        "searches": sum(1 + int(r["audit"]) for r in records),
        "roots": sum((1 + int(r["audit"])) * r["n"] for r in records),
        "physical": sum((1 + int(r["audit"])) * r["physical"] for r in records),
        "calls": sum((1 + int(r["audit"])) * r["waves"] for r in records),
        "elapsed_ns": meta["elapsed_ns"],
        "cpu_s": cpu,
        "peak_kib": int(rss),
        "setup_ns": ready["setup_ns"],
        "load_ns": ready["load_ns"],
        "samples": len(samples),
        "partial_sample": truncated,
        "gpu_mean": mean(util),
        "gpu_max": max(util),
        "before_mib": fields(meta["before"])[1],
        "peak_mib": max(mem),
        "mean_w": mean(power),
        "mean_mhz": mean(clock),
    }


def fmt(value):
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (float, Fraction)):
        require(math.isfinite(value), "non-finite summary")
        return f"{float(value):.12g}"
    return str(value)


def tsv(rows):
    keys = list(rows[0])
    require(all(list(row) == keys for row in rows), "table schema")
    data = ["\t".join(keys), *("\t".join(map(fmt, row.values())) for row in rows)]
    return ("\n".join(data) + "\n").encode("ascii")


def verify(folder, fresh=False, *, pending=False):
    session = s.read(folder / "session.json")
    keys = session["keys"]
    frozen = s.verify(keys)
    if not fresh:
        prior = amend.initial(folder)
        amend.same(prior, session)
        if not pending:
            s.workload.checked(HERE / "records.sha256", s.inventory(folder))
        require(
            s.read(HERE / "timing.json")
            == {k: v for k, v in session.items() if k != "keys"}
            and (pending or s.read(HERE / "reveals.json") == keys),
            "wrong registered attempt",
        )
        require(
            all(
                session[k] == frozen[k] for k in ("worker", "board", "rustc", "sources")
            ),
            "wrong hardware or binary",
        )
    require(
        session["purpose"] == ("replay" if fresh else "registered")
        and session["source"] == s.sha(HERE / "source.sha256")
        and session["library"] == frozen["library"]
        and session["cpu"] != session["sampler"]
        and session["sources"] == s.build_sources(),
        "source or mode mismatch",
    )
    receipt = s.read(folder / "complete.json")
    require(
        receipt["jobs"] == len(order.JOBS) and not (folder / "failed.json").exists(),
        "unfinished collection",
    )
    base = folder if fresh else folder / "initial"
    boards, labels = s.inputs(base / "input")
    end = session["start"] if fresh else prior["start"]
    expected, rows, ready, processes, plans, warm = {}, [], [], [], [], []
    for job in order.JOBS:
        dest = (base if job == "audit" else folder) / job
        setup, records, meta = check.read(
            dest, order.requests(job, keys), boards, labels, expected
        )
        require(end <= meta["started"], "process order")
        end = meta["started"] + meta["elapsed_ns"]
        processes.append(resources(dest, meta, setup, records, job))
        plans.extend({"process": job, **p} for p in setup["plans"])
        if job == "audit":
            check.storage(expected)
            if not fresh:
                amend.explain(expected)
                require(end <= session["start"], "timing overlaps initial audit")
                end = session["start"]
            continue
        p = len(ready)
        ready.append(setup)
        for row in records:
            if row["phase"] == "warm":
                warm.append(
                    {
                        "process": p,
                        "mode": row["mode"],
                        "n": row["n"],
                        "budget": row["budget"],
                        "ns": row["ns"],
                        "root_ns": row["root_ns"],
                        "prepare_ns": row["prepare_ns"],
                    }
                )
            else:
                rows.append({"process": p, **row})
    require(end <= receipt["finish"], "early completion")
    tables, valid = decisions.tables(expected, labels)
    tables.update(ratios.tables(rows, ready, valid))
    match = {
        (row["n"], row["budget"], row["left"], row["right"]): row
        for row in tables["agreement.tsv"]
    }
    for row in tables["gates.tsv"]:
        pair = match[row["n"], row["budget"], row["left"], row["right"]]
        row["identical"] = pair["identical"]
        row["real_roots"] = pair["real_roots"]
    tables["decomposition.tsv"] = decompose(rows, expected, labels)
    tables.update({"runs.tsv": processes, "setup.tsv": plans, "warm.tsv": warm})
    return {name: tsv(items) for name, items in tables.items()}


def decompose(rows, expected, labels):
    """Additional descriptive comparisons of the complete service designs."""
    runs = decisions.group(expected, labels)
    summary = []
    for n in order.SHAPES:
        for b in order.BUDGETS:
            totals = {
                mode: sum(
                    r["ns"]
                    for r in rows
                    if (r["n"], r["budget"], r["mode"]) == (n, b, mode)
                )
                for mode in order.MODES
            }
            comparison = decisions.compare(runs[n, b, "eager"], runs[n, b, "host"])
            summary.append(
                {
                    "n": n,
                    "budget": b,
                    "queue_over_capture": Fraction(totals["queue"], totals["capture"]),
                    "capture_over_eager": Fraction(totals["capture"], totals["eager"]),
                    "eager_over_host": Fraction(totals["eager"], totals["host"]),
                    "queue_over_host": Fraction(totals["queue"], totals["host"]),
                    "eager_host_actions": comparison["actions"],
                    "eager_host_traces": comparison["traces"],
                    "eager_host_real": comparison["real_roots"],
                }
            )
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    if args.fresh and (not args.out or args.out.resolve() == HERE):
        cli.error("choose a new --out for a fresh measurement")
    tables = verify(args.records, args.fresh)
    if args.out:
        args.out.mkdir(parents=True)
    for name, data in tables.items():
        if args.out:
            s.write(args.out / name, data)
        else:
            s.workload.checked(HERE / name, data)
    print(
        f"Verified {len(tables)} tables, including all requests and the independent board replay."
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, IndexError, KeyError, EOFError, TypeError) as exc:
        sys.exit(f"Resident review failed: {exc}")
