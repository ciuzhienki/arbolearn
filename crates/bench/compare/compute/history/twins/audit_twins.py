"""Check the exact archive or all deterministic results of a fresh collection."""

import argparse
import gzip
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import accounting
import outcomes
import policies
import values
import worlds as w
from build import FLAGS
from collect_twins import PREBLIND
from read_twins import read
from worlds import BLIND, FILES, HERE, PANELS, digest, require

VARIABLE = {"costs.tsv", "panels.tsv", "records.sha256"}


def inventory(folder):
    require(
        folder.is_dir() and {f.name for f in folder.iterdir()} == set(FILES),
        "wrong or missing archive",
    )
    require(
        all((folder / n).is_file() and not (folder / n).is_symlink() for n in FILES),
        "invalid record type",
    )
    return w.manifest(folder, FILES)


def environment(folder, env):
    require(
        env["source_sha256"] == w.fingerprint()
        and env["seeds_sha256"] == digest(HERE / "seeds.tsv")
        and env["fixed_sha256"] == digest(folder / "selected.tsv"),
        "input drift",
    )
    require(
        env["flags"] == FLAGS
        and env["workers"] == 2
        and set(env["panels"]) == set(PANELS),
        "wrong environment",
    )
    for key in (
        "arch",
        "system",
        "processor",
        "python",
        "compiler",
        "synchronization",
        "contention",
    ):
        require(bool(env[key]), "missing provenance")
    require(env["fixed_sha256"] == PREBLIND["selected"], "different initial choice")
    records = [("panel", "payload_sha256")]
    for panel in PANELS:
        item = env["panels"][panel]
        body = folder / f"{panel}.bin.gz"
        require(
            item["body_sha256"] == digest(body)
            and item["time_sha256"] == digest(folder / f"{panel}.time.gz"),
            "wrong bytes",
        )
        with gzip.open(body) as f:
            hashed = hashlib.file_digest(f, "sha256").hexdigest()
        require(item["payload_sha256"] == hashed, "payload hash")
        if panel in PREBLIND:
            require(hashed == PREBLIND[panel], "old task payload changed")
        records.append((panel, hashed))
        durations = [item["seconds"]]
        if panel not in BLIND:
            durations.append(env[panel + "_seconds"])
        require(all(math.isfinite(x) and x > 0 for x in durations), "invalid duration")
    return w.text(records)


def audit(folder, fresh=False, export=None):
    start = time.perf_counter()
    original = inventory(folder)
    if not fresh and export is None:
        require(
            original == (HERE / "records.sha256").read_text(), "wrong archive digest"
        )
    env = json.loads((folder / "environment.json").read_text())
    result = {"records.sha256": original, "payload.tsv": environment(folder, env)}
    roots = w.roots()
    times = {k: accounting.times(folder, k) for k in PANELS}
    fixed, dev, lock = policies.tune(
        read(folder, "development", roots["development"]), values.score
    )
    require(
        lock == (folder / "selected.tsv").read_text(), "different development choices"
    )
    result.update(
        {
            "development.tsv": dev,
            "selected.tsv": lock,
            "costs.tsv": accounting.costs(times, fixed),
            "panels.tsv": accounting.panels(env),
        }
    )
    validation = defaultdict(list)
    groups = defaultdict(list)
    for panel in ("validation", *BLIND):
        target = groups if panel in BLIND else validation
        for record in read(folder, panel, roots[panel]):
            for key, row in values.evaluate_law(*record, fixed):
                target[key].append(row)
        print(
            f"Checked {panel} in {time.perf_counter() - start:.2f} cumulative seconds.",
            flush=True,
        )
    result["validation.tsv"] = outcomes.validation(validation)
    result.update(outcomes.summaries(groups))
    require(
        inventory(folder) == original and w.fingerprint() == env["source_sha256"],
        "inputs changed",
    )
    if export is None:
        for name, body in result.items():
            if not (fresh and name in VARIABLE):
                require(body == (HERE / name).read_text(), f"changed result {name}")
    else:
        export.mkdir(exist_ok=True, parents=True)
        require(not any(export.iterdir()), "use an empty output directory")
        for name, body in result.items():
            with (export / name).open("x") as stream:
                stream.write(body)
    print(
        f"Checked {2 * sum(PANELS.values())} paired jobs in {time.perf_counter() - start:.2f} seconds."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fresh",
        action="store_true",
        help="compare numerical payloads after a new run",
    )
    mode.add_argument(
        "--export", type=Path, help="generate compact results in a new directory"
    )
    args = parser.parse_args()
    audit(args.records, args.fresh, args.export)
