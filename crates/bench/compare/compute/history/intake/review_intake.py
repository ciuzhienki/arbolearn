"""Check immutable evidence or a clean retraining and recompute all decisions."""

import argparse
import gzip
import hashlib
import json
import math
import tempfile
from pathlib import Path

import intake_data as d
import intake_results as results
from build_intake import FLAGS, prepare
from collect_intake import execute, process
from intake_data import HERE, PANEL, digest, require, w


def inventory(folder):
    require(
        folder.is_dir() and {p.name for p in folder.iterdir()} == set(d.FILES),
        "missing or unexpected records",
    )
    require(
        all(not p.is_symlink() and p.is_file() for p in folder.iterdir()),
        "invalid record",
    )
    return w.manifest(folder, d.FILES)


def check_environment(folder):
    info = json.loads((folder / "environment.json").read_text())
    require(
        info["source_sha256"] == d.source()
        and info["seeds_sha256"] == digest(HERE / "seeds.tsv")
        and info["selected_sha256"] == digest(folder / "selected.tsv"),
        "input digest",
    )
    require(
        info["flags"] == FLAGS
        and info["workers"] in (1, 2)
        and set(info["panels"]) == set(PANEL),
        "metadata",
    )
    require(
        all(
            info[k]
            for k in (
                "arch",
                "processor",
                "python",
                "system",
                "rustc",
                "contention",
                "sync",
            )
        ),
        "environment",
    )
    times = [info["build_s"]]
    payload = [("panel", "sha256")]
    for name in PANEL:
        item = info["panels"][name]
        body = folder / f"{name}.bin.gz"
        require(
            item["body_sha256"] == digest(body)
            and item["time_sha256"] == digest(folder / f"{name}.time.gz"),
            "changed bytes",
        )
        with gzip.open(body) as f:
            fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
        require(fingerprint == item["payload_sha256"], "payload")
        payload.append((name, fingerprint))
        times.extend(item[k] for k in ("seconds", "checks_s", "plans_ns", "rank_ns"))
    require(all(math.isfinite(x) and x > 0 for x in times), "clock")
    return info, w.text(payload)


def verify(folder, fresh=False, export=None):
    inputs = inventory(folder)
    if not fresh and export is None:
        require(inputs == (HERE / "records.sha256").read_text(), "archive mismatch")
    info, payload = check_environment(folder)
    tables = {"records.sha256": inputs, "payload.tsv": payload}
    clocks = {}
    with tempfile.TemporaryDirectory() as tmp:
        root, _ = prepare(Path(tmp))
        exe, counter = root / "worker", root / "counts"
        fixed = {}
        for name, root in d.roots().items():
            with gzip.open(folder / f"{name}.bin.gz") as stream:
                for job in d.jobs(name, root):
                    if job.index == 0:
                        reproduced, _ = execute(exe, job)
                        require(
                            stream.read(len(reproduced)) == reproduced, "witness replay"
                        )
                    else:
                        stream.seek(record_size(), 1)
                require(not stream.read(1), "replay tail")
            clocks[name] = results.clocks(folder, name)
            result, measured = process(folder, name, root, counter, fixed)
            require(
                measured["scored_starts"] == info["panels"][name]["scored_starts"],
                "score count",
            )
            if name == "development":
                fixed, table = result
                require(
                    table == (folder / "selected.tsv").read_text(),
                    "independent choices",
                )
                tables["selected.tsv"] = table
            elif name == "screen":
                tables.update(result)
    tables["costs.tsv"] = results.costs(info, clocks)
    if export is not None:
        require(not fresh, "cannot export a retraining")
        export.mkdir()
        for name, text in tables.items():
            (export / name).write_text(text)
    else:
        for name, text in tables.items():
            if fresh and name == "records.sha256":
                continue
            if fresh and name == "costs.tsv":

                def counts(x):
                    return [line.split("\t")[:11] for line in x.splitlines()]

                require(
                    counts(text) == counts((HERE / name).read_text()), "cost counts"
                )
                continue
            require(text == (HERE / name).read_text(), f"changed result {name}")
    print("Verified", len(tables), "tables and inventories")


def record_size():
    # Nonwitness records contain two masks, two budgets, two base fits, and ten branches per endpoint.
    labels = (4 * 18 + 8 * 90) * 12
    policies = 48 * (12 + 19 * 132)
    trace = 2 * 3 * sum((t - 84) + 11 * t for t in d.BUDGETS)
    return w.HEAD.size + 90 + labels + policies + trace


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--records", required=True, type=Path)
    arg.add_argument("--fresh", action="store_true")
    arg.add_argument("--export", type=Path)
    opts = arg.parse_args()
    verify(opts.records, opts.fresh, opts.export)
