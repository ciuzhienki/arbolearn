"""Restore and verify the archive, or fit once from the frozen source snapshot."""

import argparse
import hashlib
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter_ns

from analysis import bill, calibrate, screen
from packets import collect
from schedule import HERE, PANEL, TASKS, digest, manifest, require, seeds

HEADERS = {
    "selection": "task design code loss period rate read value selected fixed",
    "windows": "task stop budget_ns um adam",
    "price": "task same um_ns a_ns g_ns um_over_a um_over_g grid_ns grid_export_ns grid_inference_ns break_even um1000_ns a1000_ns g1000_ns samples1000 tuning_samples vs_a_ok vs_g_ok thousand_ok",
    "policies": "task design basis stop region method passes value regret optimal agreement gap_error",
    "paired": "task design region control required early late mean se severe reverse worst passed",
    "contrasts": "task design basis stop region control mean se losses severe reverse worst best",
    "costs": "task design basis stop method passes draws updates sampling_ns learning_ns mean_ns export_ns total_ns inference_ns",
    "groups": "task stop rms mean_rate_term covariance total_change pooled_rate mean_rate",
    "rates": "task design stop method zeros rejected histories_with_rejections most_rejections peak online_gap mean_gap",
    "witness": "panel task design code updates queries max_error",
    "decision": "task distinct roles_passed time_mean time_ok cost_ok passed",
    "resources": "panel task histories draws extra sampling_ns order_ns init_ns update_ns average_ns inference_ns split_ns plan_ns fits updates wall_ns child_s high_water_kib label_ns audit_ns selection_ns",
}
FREEZE = ("selection", "windows")
TIME = {"windows", "resources", "price", "costs"}
FILES = tuple(
    f"{p}-{t}.{s}" for p in PANEL for t in TASKS for s in ("txt.gz", "json")
) + ("choices.sha256", "dispatch.txt", "reserve.txt")
SHARED = ("task.rs", "oracle.py", "records.py", "slope/design.py", "slope/audit.py")
LOCAL = (
    "protocol.md",
    "seeds.tsv",
    "model.rs",
    "optimizer.rs",
    "tape.rs",
    "worker.rs",
    "tests.rs",
    "schedule.py",
    "checks.py",
    "packets.py",
    "analysis.py",
    "review.py",
    "test_tangent.py",
)


def sources():
    root = HERE.parents[5]
    listed = [HERE.parent / name for name in SHARED] + [HERE / name for name in LOCAL]
    return manifest(root, [p.relative_to(root) for p in listed])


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


def render(rows):
    def word(x):
        if isinstance(x, float):
            require(math.isfinite(x), "nonfinite summary")
            return f"{x:.12g}"
        return str(x)

    require(all(len(r) == len(rows[0]) for r in rows), "column count")
    return "".join("\t".join(map(word, r)) + "\n" for r in rows)


def fresh(path, data):
    with path.open("x") as file:
        file.write(data)


def compare(write, name, data):
    if write:
        fresh(HERE / name, data)
    else:
        require(data == (HERE / name).read_text(), name)


def original_dates(task):
    result = {}
    for line in (HERE / "windows.tsv").read_text().splitlines()[1:]:
        k, t, cap, u, a = line.split()
        if k == task:
            result[int(t)] = (float(cap), int(u), int(a))
    return result


def job(args):
    panel, task, keys, worker, folder, plan, retrained = args
    stats = {k: [] for k in HEADERS}
    rows, fingerprint = collect((panel, task), keys, plan[:2], worker, folder, stats)
    selection = 0
    if panel == "development":
        dates = original_dates(task) if retrained else {}
        start = perf_counter_ns()
        picks, limits = calibrate(task, rows, stats, dates)
        elapsed = perf_counter_ns() - start
        file = folder / f"{task}.txt"
        if worker:
            fresh(file, f"{elapsed}\n")
        selection = int(file.read_text())
        require(selection > 0, "selection time")
        plan = (picks, limits, bill(rows))
    else:
        screen(task, rows, plan[:2], plan[2], stats)
    stats["resources"][-1] += (selection,)
    return stats, fingerprint, plan


def assert_table(write, retrained, name, rows):
    if retrained and name == "decision":
        data = (HERE / "decision.tsv").read_text().splitlines()
        require(len(data) == len(rows), "decision count")
        for expected, line in zip(data, render(rows).splitlines(), strict=True):
            require(
                expected.split("\t")[:-2] == line.split("\t")[:-2], "nontiming gate"
            )
    elif not retrained or name not in TIME:
        compare(write, f"{name}.tsv", render(rows))


def review(records, worker=None, write=False, retrained=False, workers=1):
    binary = locked()
    keys = seeds()
    if worker:
        require(write != retrained, "select original or fresh run")
        if write:
            require(digest(worker) == binary, "compiled worker")
        records.mkdir(exist_ok=False)
    else:
        require(not write, "writing requires collection")
        require({p.name for p in records.iterdir()} == set(FILES), "archive inventory")
        if not retrained:
            compare(False, "records.sha256", manifest(records, FILES))
    plans = {k: ({}, {}, 0) for k in TASKS}
    tables = {k: [v.split()] for k, v in HEADERS.items()}
    hashes = []
    for phase in PANEL:
        inputs = [
            (phase, t, keys[phase, t], worker, records, plans[t], retrained)
            for t in TASKS
        ]
        if workers == 1:
            results = list(map(job, inputs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(job, inputs))
        for task, (data, fingerprint, plan) in zip(TASKS, results, strict=True):
            for k, v in data.items():
                tables[k].extend(v)
            hashes.append(fingerprint)
            plans[task] = plan
        if phase == "development":
            lines = ""
            for name in FREEZE:
                snapshot = render(tables[name])
                compare(write, f"{name}.tsv", snapshot)
                lines += (
                    f"{hashlib.sha256(snapshot.encode()).hexdigest()}  {name}.tsv\n"
                )
            path = records / "choices.sha256"
            if worker:
                fresh(path, lines)
            require(path.read_text() == lines, "calibration lock")
    pairs = tables["decision"][1:]
    require(len(pairs) == 2, "task decisions")
    tables["decision"].append(
        (
            "both",
            sum(r[1] for r in pairs),
            sum(r[2] for r in pairs),
            "",
            *(int(all(r[i] for r in pairs)) for i in (4, 5, 6)),
        )
    )
    if worker:
        require({p.name for p in records.iterdir()} == set(FILES), "outputs")
    if write:
        compare(True, "records.sha256", manifest(records, FILES))
    compare(write, "observations.sha256", "".join(hashes))
    for k, v in tables.items():
        if k not in FREEZE:
            assert_table(write, retrained, k, v)
    if retrained:
        return "Fresh fit agrees on deterministic results. Timings are independent.\n"
    return render(tables["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    parser.add_argument(
        "--write", action="store_true", help="record once in a new snapshot"
    )
    parser.add_argument(
        "--retrained",
        action="store_true",
        help="check deterministic results at the original prefix dates",
    )
    print(review(**vars(parser.parse_args())), end="")
