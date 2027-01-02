"""Screen fixed empirical banks or independently verify every policy and resource table."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter_ns

from bank import BUDGETS, HERE, HISTORIES, ROOT, case, digest, manifest, require, seeds
from packets import neural, planners
from study import planner_results, summarize

HEADERS = {
    "opportunity": "bank histories draws uniform optimal empirical gap mean_solves eligible",
    "policies": "bank nominal role key value se scaled_regret worst_regret minimum severe_vs_optimum",
    "costs": "bank nominal role key setup_ns fit_ns average_ns export_ns query_ns total_ns",
    "selection": "bank key method rate read multiplier value selected F Fplus early late held",
    "direct": "bank nominal g_ns plan_ns ratio",
    "ledger": "bank method fits steps cells residuals freezes clips target_min target_max exports update_ns average_ns export_query_ns",
    "paired": "bank nominal control pairs mean se worst best wins ties losses severe reverse",
    "allowance": "bank nominal method bonus_steps g_ns extra_ns ratio funded",
    "witness": "bank method steps comparisons max_error",
    "decision": "bank admitted quality worst severe safe funded advance",
    "resources": "phase jobs observations generation_ns bank_ns billed_ns wall_ns cpu_s high_kib audit_ns analysis_ns",
}
FILES = ("plan.txt.gz", "fit.txt.gz", "resources.json", "admission.sha256")
SHARED = (
    "holding/protocol.md",
    "holding/gate.tsv",
    "holding/operator_q.py",
    "holding/screen.py",
    "eligibility/law.py",
    "eligibility/design.py",
)
LOCAL = (
    "protocol.md",
    "seeds.tsv",
    "reserve.sha256",
    "worker.rs",
    "tests.rs",
    "fit.rs",
    "rows.rs",
    "bank.py",
    "packets.py",
    "replay.py",
    "study.py",
    "review.py",
    "test_fit.py",
)


def sources():
    listed = [HERE.parents[1] / name for name in SHARED] + [
        HERE / name for name in LOCAL
    ]
    return manifest(ROOT, [p.relative_to(ROOT) for p in listed])


def locked():
    require(sources() == (HERE / "source.sha256").read_text(), "source manifest")
    header, *rows = (HERE / "lock.tsv").read_text().splitlines()
    hashes = {
        name: checksum for _, name, checksum in (item.split("\t") for item in rows)
    }
    require(
        header == "utc\tfile\tsha256"
        and len(rows) == 3
        and set(hashes) == {"source.sha256", "worker", "seeds.tsv"},
        "lock",
    )
    for f in ["source.sha256", "seeds.tsv"]:
        require(hashes[f] == digest(HERE / f), f)
    return hashes["worker"]


def render(name, rows):
    def word(x):
        if isinstance(x, float):
            require(math.isfinite(x), "nonfinite summary")
            return f"{x:.12g}"
        return str(x)

    data = [HEADERS[name].split(), *rows]
    require(all(len(r) == len(data[0]) for r in data), f"{name} column count")
    return "".join("\t".join(map(word, r)) + "\n" for r in data)


def fresh(path, data):
    with path.open("x") as file:
        file.write(data)


def compare(write, name, data):
    if write:
        fresh(HERE / name, data)
    else:
        require(data == (HERE / name).read_text(), name)


def check_tables(stats, write, retrained):
    for name, rows in stats.items():
        text = render(name, rows)
        if retrained and name in ("costs", "resources", "allowance", "direct"):
            continue
        if retrained and name in ("ledger", "decision"):
            suffix = 3 if name == "ledger" else 2
            old = (HERE / f"{name}.tsv").read_text().splitlines()
            for a, b in zip(old, text.splitlines(), strict=True):
                require(
                    a.split("\t")[:-suffix] == b.split("\t")[:-suffix],
                    f"deterministic {name}",
                )
        else:
            compare(write, f"{name}.tsv", text)


def resources(stats, records, active, work, timers):
    path = records / "resources.json"
    if timers:
        fresh(path, json.dumps(timers) + "\n")
    setup, plan, report, fit, analysis = json.loads(path.read_text())
    require(setup > 0, "generation")
    for name, sizes, stamp, clocks, summary, (billed, bank) in (
        ("plan", BUDGETS, setup, plan, report, work[0]),
        ("fit", active, 0, fit, analysis, work[1]),
    ):
        wall, cpu, peak, audit = clocks
        require(audit > 0 and summary > 0, "audit timing")
        if sizes:
            require(wall >= billed > bank >= 0 and min(cpu, peak) > 0, "worker timing")
        else:
            require(wall == billed == bank == cpu == peak == 0, "ineligible work")
        stats["resources"].append(
            (
                name,
                HISTORIES * len(sizes),
                44 * HISTORIES * sum(sizes),
                stamp,
                bank,
                billed,
                wall,
                cpu,
                peak,
                audit,
                summary,
            )
        )


def review(records, worker=None, write=False, retrained=False):
    binary = locked()
    if worker:
        require(write != retrained, "select original or fresh run")
        if write:
            require(digest(worker) == binary, "compiled worker")
        records.mkdir(exist_ok=False)
    else:
        require(not write, "writing requires collection")
        require(records.is_dir(), "missing holding records")
        require({p.name for p in records.iterdir()} == set(FILES), "archive inventory")
        if not retrained:
            compare(False, "records.sha256", manifest(records, FILES))
    stats = {name: [] for name in HEADERS}
    start = perf_counter_ns()
    cases = [case(i, k) for i, k in enumerate(seeds())]
    require(len({x.tag for x in cases}) == HISTORIES, "bank identities")
    setup = perf_counter_ns() - start
    plans, rounds, phash, work0, plan = planners(worker, records, cases)
    start = perf_counter_ns()
    active = planner_results(plans, rounds, stats)
    gate = render("opportunity", stats["opportunity"])
    report = perf_counter_ns() - start
    path = records / "admission.sha256"
    line = hashlib.sha256(gate.encode()).hexdigest() + "  opportunity.tsv\n"
    if worker:
        fresh(path, line)
    require(path.read_text() == line, "eligibility")
    models, fhash, work1, fit = neural(worker, records, cases, active, stats)
    start = perf_counter_ns()
    summarize(models, plans, stats)
    analysis = perf_counter_ns() - start
    timers = (setup, plan, report, fit, analysis) if worker else None
    setup0 = sum(item.setup for row in plans.values() for item in row)
    setup1 = sum(next(iter(h.values())).setup for row in models.values() for h in row)
    resources(stats, records, active, ((work0, setup0), (work1, setup1)), timers)
    require({p.name for p in records.iterdir()} == set(FILES), "outputs")
    if write:
        compare(True, "records.sha256", manifest(records, FILES))
    compare(write, "observations.sha256", f"{phash}  plan\n{fhash}  fit\n")
    check_tables(stats, write, retrained)
    if retrained:
        original = (HERE / "decision.tsv").read_text()
        current = render("decision", stats["decision"])
        notice = "A timing gate changed.\n" if original != current else ""
        return (
            "Deterministic results agree. Timings are independent.\n"
            + notice
            + "Original decisions\n"
            + original
            + "Fresh decisions\n"
            + current
        )
    return render("decision", stats["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--worker", type=Path)
    parser.add_argument(
        "--write", action="store_true", help="record once in a new snapshot"
    )
    parser.add_argument(
        "--retrained",
        action="store_true",
        help="verify fresh results independently of historical clocks",
    )
    print(review(**vars(parser.parse_args())), end="")
