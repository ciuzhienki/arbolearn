# usage: python3 -BS review.py --records DIRECTORY [--write DIRECTORY] [--retrained]
"""Verify all fallback records, compare the auxiliary tables, and print the 30 tests."""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import contrasts
import inspect_runs
from design import DIR, PANELS, blocks
from records import canonical, digest, manifest, require, verify

FILES = sorted(
    [f"{x}.jsonl.xz" for x in PANELS]
    + [f"{x}-cost.json" for x in PANELS]
    + ["development.json", "validation.json"]
)


def check(folder, retrained):
    require(folder.is_dir(), f"missing fallback records directory {folder}")
    found = {p.name for p in folder.iterdir()}
    missing = set(FILES) - found
    require(not missing, f"missing fallback records {sorted(missing)}")
    require(found == set(FILES), "unexpected records in fallback directory")
    hashes = manifest(folder, FILES)
    if not retrained:
        require(hashes == (DIR / "records.sha256").read_text(), "record hash mismatch")
        verify(DIR / "selection.sha256", folder)
    verify(DIR / "collector.sha256", DIR)
    verify(DIR / "analysis.sha256", DIR)
    verify(DIR / "picks.sha256", DIR)
    source = (DIR / "worker.sha256").read_text().split()[0]
    workers = set()
    for name, size in PANELS.items():
        info = json.loads((folder / f"{name}-cost.json").read_bytes())
        require(
            info["panel"] == name and info["seeds"] == size and info["jobs"] >= 1,
            "wrong panel size",
        )
        require(
            info["source"] == source
            and info["sha256"] == digest(folder / f"{name}.jsonl.xz"),
            "wrong worker input or record",
        )
        require(
            all(
                math.isfinite(info[k]) and info[k] > 0
                for k in ("worker_s", "wall_s", "controller_s")
            ),
            "missing timing",
        )
        workers.add(info["worker"])
        for artifact in ("development", "validation"):
            present = list(PANELS).index(artifact) < list(PANELS).index(name)
            expected = digest(folder / f"{artifact}.json") if present else None
            require(info[artifact] == expected, "calibration mismatch")
    require(len(workers) == 1, "different collectors")


def analyze(folder, retrained):
    check(folder, retrained)
    bases = blocks(DIR / "seeds.tsv")
    picks = inspect_runs.confirmed(folder, bases)
    require(
        canonical(picks) == (DIR / "picks.json").read_bytes(), "new validation control"
    )
    by_task = defaultdict(list)
    for panel in ("a", "b"):
        for key, runs in inspect_runs.panel(folder, bases, panel).items():
            by_task[key].extend(runs)
    summary, gates = contrasts.comparisons(by_task, picks)
    return {
        "summary.tsv": summary,
        "gates.tsv": gates,
        "metrics.tsv": contrasts.matrix(by_task),
        "groups.tsv": contrasts.strata(by_task, picks),
        "selection.tsv": contrasts.selection(
            json.loads((folder / "development.json").read_bytes()),
            json.loads((folder / "validation.json").read_bytes()),
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="python3 -BS review.py --records DIRECTORY [--write DIRECTORY] [--retrained]",
    )
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument(
        "--write", type=Path, help="print the tables to a fresh directory"
    )
    parser.add_argument(
        "--retrained", action="store_true", help="accept fresh run metadata"
    )
    args = parser.parse_args()
    if args.retrained and not args.write:
        parser.error("--retrained needs --write")
    try:
        result = analyze(args.records, args.retrained)
        if args.write:
            args.write.mkdir(parents=True, exist_ok=False)
            for name, data in result.items():
                (args.write / name).write_text(data)
        else:
            for name, data in result.items():
                if name != "summary.tsv":
                    require((DIR / name).read_text() == data, f"changed {name}")
        sys.stdout.write(result["summary.tsv"])
    except (OSError, ValueError, KeyError, EOFError) as error:
        parser.error(str(error))
