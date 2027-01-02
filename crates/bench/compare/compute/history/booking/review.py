"""Fit new booking histories or verify every locked bank and exported policy."""

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter_ns

from packets import collect
from study import calibrate, coverage, screen, verdict
from world import HERE, LAW, PANEL, digest, manifest, require, streams

HEADERS = {
    "selection": "law passes model band period rate updates read validation chosen",
    "policies": "law passes gap method value se regret worst_regret disagreement nonfinal minimum severe_vs_optimum",
    "contrasts": "law passes gap left right logs mean se lower replacement wins ties losses worst best severe reverse margin passes_gate",
    "risks": "law left right logs severe reverse upper primary",
    "costs": "law passes gap model calls reads backups model_rows updates buffer_bytes table_bytes buffer_ns fit_ns mean_steps export_ns total_ns query64_ns clip_fraction",
    "population": "law passes optimum by_date by_capacity linear structural_regret sampling_regret table_bias bias_se",
    "ledger": "panel law draws draw_ns buffer_ns constructions updates reads fit_ns mean_steps export_ns query_ns",
    "resources": "panel law histories labels child_wall_ns child_cpu_s child_upper_kib labels_ns verification_ns analysis_ns",
    "witness": "panel law passes gap code updates readouts max_error",
    "support": "mask passes calls omitted direct direct_total pooled pooled_total band band_total method status",
    "decision": "law mean_passed mean_tests risk_passed risk_tests ratio4 ratio32 speed_or_joint",
}
FREEZE = ("selection",)
TIME = {"resources", "costs", "ledger"}
FILES = tuple(
    f"{p}-{t}.{s}" for p in PANEL for t in LAW for s in ("txt.gz", "json")
) + ("choices.sha256",)
SHARED = ("task.rs", "oracle.py", "records.py", "slope/design.py")
LOCAL = (
    "protocol.md",
    "seeds.tsv",
    "worker.rs",
    "tests.rs",
    "case.rs",
    "tables.rs",
    "net.rs",
    "world.py",
    "tables.py",
    "witness.py",
    "packets.py",
    "study.py",
    "review.py",
    "test_booking.py",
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


def job(inputs):
    panel, task, keys, worker, folder, plan = inputs
    stats = {k: [] for k in HEADERS}
    rows, labels, costs, billed, fingerprint = collect(
        panel, task, keys, plan, worker, folder, stats
    )
    start = perf_counter_ns()
    if panel == "development":
        plan = calibrate(task, rows, labels, stats)
    else:
        screen(task, rows, plan, stats)
    elapsed = perf_counter_ns() - start
    path = folder / f"{panel}-{task}.json"
    if worker:
        fresh(path, json.dumps([*costs, elapsed]) + "\n")
    wall, cpu, peak, label_ns, verify_ns, analysis_ns = json.loads(path.read_text())
    require(
        (label_ns > 0) == (panel == "development")
        and min(cpu, peak, verify_ns, analysis_ns) > 0
        and wall >= billed > 0,
        "timing",
    )
    stats["resources"].append(
        (
            panel,
            task,
            len(keys),
            len(labels) * 56 * 64,
            wall,
            cpu,
            peak,
            label_ns,
            verify_ns,
            analysis_ns,
        )
    )
    return stats, fingerprint, plan


def assert_table(write, retrained, name, rows):
    if retrained and name == "decision":
        data = (HERE / "decision.tsv").read_text().splitlines()
        require(len(data) == len(rows), "decision count")
        for expected, line in zip(data, render(rows).splitlines(), strict=True):
            require(
                expected.split("\t")[:-3] == line.split("\t")[:-3], "nontiming gate"
            )
    elif not retrained or name not in TIME:
        compare(write, f"{name}.tsv", render(rows))


def review(records, worker=None, write=False, retrained=False, workers=1):
    binary = locked()
    keys = streams()
    if worker:
        require(write != retrained, "select original or fresh run")
        if write:
            require(digest(worker) == binary, "compiled worker")
        records.mkdir(exist_ok=False)
    else:
        require(not write, "writing requires collection")
        require(records.is_dir(), "missing booking records")
        require({p.name for p in records.iterdir()} == set(FILES), "archive inventory")
        if not retrained:
            compare(False, "records.sha256", manifest(records, FILES))
    plans = {k: None for k in LAW}
    tables = {k: [v.split()] for k, v in HEADERS.items()}
    hashes = []
    for phase in PANEL:
        inputs = [(phase, t, keys[phase, t], worker, records, plans[t]) for t in LAW]
        if workers == 1:
            results = list(map(job, inputs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(job, inputs))
        for task, (data, fingerprint, plan) in zip(LAW, results, strict=True):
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
    if worker:
        require({p.name for p in records.iterdir()} == set(FILES), "outputs")
    if write:
        compare(True, "records.sha256", manifest(records, FILES))
    compare(write, "observations.sha256", "".join(hashes))
    tables["support"].extend(coverage())
    tables["decision"].append(verdict(tables["decision"][1:]))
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
        help="check new forecasts and decisions independently of historical clocks",
    )
    print(review(**vars(parser.parse_args())), end="")
