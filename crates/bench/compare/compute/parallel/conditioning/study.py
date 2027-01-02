"""Rebuild the tables from verified menus and the two saved clock passes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import costs
import native
from inference import summaries, table
from panels import HERE, panels
from payoff import check, physical, run


def inventory():
    index = HERE / "scoring.sha256"
    for line in index.read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    return sha256(index.read_bytes()).hexdigest()


def study(args):
    check(args.jobs >= 1, "positive worker count")
    args.work.mkdir(parents=True)
    exe = args.work.resolve() / "reader"
    native.build(exe)
    clock = args.records / "clock.json.gz"
    with panels() as (api, service):
        groups = ("validation",) if args.measure else service.GROUPS
        if args.keys:
            keys = {k: (args.keys / (k + ".bin")).read_bytes() for k in groups}
        else:
            keys = api.reveal()
        observed, jobs, checks = [], [], []
        for group in groups:
            key = keys[group]
            menus, summary = api.read(args.records, group, key)
            observed.append(summary)
            count, differences = native.compare(exe, physical(menus))
            checks.append(
                {
                    "group": group,
                    "requests": count,
                    "max_abs": max(differences.values()),
                }
            )
            if group == "validation":
                if args.measure:
                    costs.measure(exe, menus, key, clock)
                latencies = costs.review(exe, menus, key, clock)
                if args.measure:
                    print(table(checks), table(latencies))
                    return
            else:
                jobs.extend((menu, key, exe) for menu in menus)
        check(len(jobs) == 192, "two test panels required")
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run, jobs))
    reports = summaries(results, latencies)
    reports.update(service=observed, clocks=latencies, agreement=checks)
    for name, rows in reports.items():
        text = table(rows)
        filename = name + ".tsv"
        with (args.work / filename).open("x") as file:
            file.write(text)
        if args.check:
            check(text == (HERE / "tables" / filename).read_text(), name)
    print(table(reports["tests"]), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--keys", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--measure", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = cli.parse_args()
    print("scoring", inventory(), flush=True)
    study(args)
