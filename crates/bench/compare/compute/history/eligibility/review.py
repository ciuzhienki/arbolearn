# usage: python3 -BS review.py --records DIR [--retrained] [--write DIR]
"""Audit the archive or a fresh run and compare the deterministic tables."""

import argparse
import gzip
import json
from pathlib import Path

from audit import check, choose
from design import HERE, PANELS, cases, digest, require, reveal, signed, sources, tsv
from report import compare, costs
from run import FLAGS, SYNC

FILES = {"develop.gz", "screen.gz", "environment.json", "selected.tsv"}


def timing(row):
    require(
        len(row) == 3 and all(type(v) is int and v >= 0 for v in row) and row[0] > 0,
        "invalid clock",
    )


def inspect(folder, retrained=False, write=None):
    require(not (write and retrained), "export only the original run")
    require(
        {p.name for p in folder.iterdir()} == FILES, "incomplete or extra panel files"
    )
    manifest = signed(folder, FILES)
    if not (retrained or write):
        require(manifest == (HERE / "records.sha256").read_text(), "record digest")
    info = json.loads((folder / "environment.json").read_text())
    require(
        info["source"] == sources() and info["flags"] == FLAGS and info["sync"] == SYNC,
        "build provenance",
    )
    require(set(info["panels"]) == set(PANELS), "unexpected panel")
    require(
        all(
            info[k]
            for k in (
                "arch",
                "cpu",
                "rustc",
                "python",
                "kernel",
                "worker",
                "allowed_cpus",
            )
        ),
        "missing metadata",
    )
    timing(info["build"])
    timing(info["elapsed"])
    keys = set()
    panels = {}
    proof = [("panel", "inputs", "payload")]
    selection = None
    for panel in PANELS:
        key = reveal(panel, HERE)
        require(key not in keys, "repeated panel")
        keys.add(key)
        requests = cases(key, panel, selection)
        row = info["panels"][panel]
        for field in ("prepare", "train", "pack", "check"):
            timing(row[field])
        require(
            row["inputs"] == digest(b"".join(req.encode() for req in requests)),
            "request digest",
        )
        raw = gzip.decompress((folder / f"{panel}.gz").read_bytes())
        fits, payload = check(requests, raw)
        require(row["payload"] == payload and row["fits"] == len(fits), "output digest")
        proof.append((panel, row["inputs"], payload))
        panels[panel] = fits
        if panel == "develop":
            selection, _, text, _ = choose(fits)
            require(
                text == (folder / "selected.tsv").read_text()
                and digest(text.encode()) == info["selected"],
                "selected choices",
            )
    tables = compare(panels) | costs(panels) | {"payload": tsv(proof)}
    if write:
        write.mkdir(parents=True, exist_ok=True)
        require(not any(write.iterdir()), "export directory must be empty")
        (write / "records.sha256").write_text(manifest)
    for name, text in tables.items():
        rows = text.splitlines()
        require(all(row.count("\t") == rows[0].count("\t") for row in rows), name)
        path = f"{name}.tsv"
        if write:
            (write / path).write_text(text)
        elif name == "segments" and retrained:

            def counts(result):
                return [row.rsplit("\t", 5)[0] for row in result.splitlines()]

            require(counts(text) == counts((HERE / path).read_text()), "segment counts")
        else:
            require(text == (HERE / path).read_text(), f"different {name} summary")
    return tables["gate"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        usage="python3 -BS review.py --records DIR [--retrained] [--write DIR]",
        description=__doc__,
    )
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--retrained", action="store_true")
    p.add_argument("--write", type=Path)
    args = p.parse_args()
    print(inspect(args.records, args.retrained, args.write), end="")
