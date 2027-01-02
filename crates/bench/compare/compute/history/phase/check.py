"""Audit a complete archived collection or compare a fresh run with the compact results."""

import argparse
import gzip
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import ledger
import phase_data as p
from build import FLAGS
from effects import ranking, summarize
from phase_data import BLIND, FILES, HERE, PANELS, digest, e, manifest, require

VARIABLE = {"panels.tsv", "costs.tsv", "records.sha256"}


def inventory(folder):
    require(folder.is_dir(), "missing phase records")
    require(
        {entry.name for entry in folder.iterdir()} == set(FILES),
        "missing or extra records",
    )
    require(
        all((folder / f).is_file() and not (folder / f).is_symlink() for f in FILES),
        "invalid record type",
    )
    return manifest(folder, FILES)


def check_env(folder, env):
    require(
        env["source_sha256"] == p.fingerprint()
        and env["seeds_sha256"] == digest(HERE / "seeds.tsv")
        and env["fixed_sha256"] == digest(folder / "selected.tsv"),
        "input mismatch",
    )
    require(
        env["workers"] == 2
        and env["flags"] == FLAGS
        and set(env["panels"]) == set(PANELS),
        "collection settings",
    )
    require(
        all(
            env[k]
            for k in (
                "arch",
                "processor",
                "system",
                "python",
                "compiler",
                "contention",
                "synchronization",
            )
        ),
        "incomplete environment",
    )
    require(
        all(
            math.isfinite(env[k]) and env[k] > 0
            for k in ("control_seconds", "validation_seconds")
        ),
        "control timing",
    )
    metadata = [("panel", "payload_sha256")]
    for name in PANELS:
        data = env["panels"][name]
        body = folder / f"{name}.bin.gz"
        require(
            data["body_sha256"] == digest(body)
            and data["time_sha256"] == digest(folder / f"{name}.time.gz"),
            "record checksum",
        )
        require(
            data["seconds"] > 0
            and math.isfinite(data["seconds"])
            and data["batch_bytes"] > 0
            and data["table_bytes"] > 0,
            "worker metadata",
        )
        require(
            all(
                data[k] == env["panels"]["a"][k] for k in ("batch_bytes", "table_bytes")
            ),
            "layout changed",
        )
        with gzip.open(body) as stream:
            payload = hashlib.file_digest(stream, "sha256").hexdigest()
        require(data["payload_sha256"] == payload, "payload checksum")
        metadata.append((name, payload))
    return e.data.text(metadata)


def check(folder, fresh=False, export=None):
    start = time.perf_counter()
    fingerprint = inventory(folder)
    if not fresh and export is None:
        require(
            fingerprint == (HERE / "records.sha256").read_text(), "wrong phase archive"
        )
    env = json.loads((folder / "environment.json").read_text())
    outputs = {"records.sha256": fingerprint, "payload.tsv": check_env(folder, env)}
    roots = p.roots()
    controls, outputs["development.tsv"] = p.tune(
        p.read(folder, "development", roots["development"], {})
    )
    outputs["selected.tsv"] = p.lock(controls)
    require(
        outputs["selected.tsv"] == (folder / "selected.tsv").read_text(),
        "failed to recover development controls",
    )
    sets = {"validation": defaultdict(list), "blind": defaultdict(list)}
    aggregate = {}
    for name, root in roots.items():
        aggregate[name] = ledger.times(folder, name)
        if name == "development":
            continue
        groups = sets["blind" if name in BLIND else "validation"]
        for row in p.read(folder, name, root, p.anchors(controls)):
            require(bool(row.tables) == (name in BLIND), "gap prediction boundary")
            groups[row.task, row.t].append(row)
        print(f"Checked {name} counts, averages, policies and rankings.", flush=True)
    outputs["panels.tsv"] = e.data.text(ledger.overhead(aggregate, env))
    outputs["costs.tsv"] = e.data.text(ledger.costs(aggregate, controls, env))
    outputs["validation.tsv"] = e.data.text(ranking(sets["validation"], controls))
    outputs.update(summarize(sets["blind"], controls))
    require(
        inventory(folder) == fingerprint and p.fingerprint() == env["source_sha256"],
        "input changed during review",
    )
    if export is None:
        for key, value in outputs.items():
            if not (fresh and key in VARIABLE):
                require((HERE / key).read_text() == value, f"summary mismatch {key}")
    else:
        export.mkdir(exist_ok=True, parents=True)
        require(not any(export.iterdir()), "use an empty output folder")
        for key, value in outputs.items():
            with (export / key).open("x") as stream:
                stream.write(value)
    print(
        f"Checked {sum(PANELS.values()) * 2} paired jobs in {time.perf_counter() - start:.3f} seconds."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fresh",
        action="store_true",
        help="compare deterministic payloads and effects after a new run",
    )
    mode.add_argument(
        "--export", type=Path, help="generate candidate summaries in an empty folder"
    )
    args = parser.parse_args()
    check(args.records, args.fresh, args.export)
