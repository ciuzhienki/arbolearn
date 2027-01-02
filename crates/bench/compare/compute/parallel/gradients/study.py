"""Collect paired replay statistics in a fresh local directory."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from collect import GROUPS, HERE, binding
from records import read, reveal
from simulate import BLOCKS, WIDTH, simulate

# isort: split
from positions import encode, expect


def score(request):
    menu, key, worker = request
    return simulate(menu, key, worker)


def run(records, keys, output, jobs):
    expect(jobs > 0 and len(set(keys.values())) == len(keys), "jobs or duplicate keys")
    output.mkdir(parents=True)
    with TemporaryDirectory(dir=output) as tmp:
        worker = Path(tmp).resolve() / "worker"
        subprocess.run(
            [
                "rustc",
                "--edition",
                "2024",
                "-Dwarnings",
                "-O",
                HERE / "worker.rs",
                "-o",
                worker,
            ],
            check=True,
        )
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for group, key in keys.items():
                menus, summary = read(records, group, key)
                requests = [(m, key, worker) for m in menus]
                rows = list(pool.map(score, requests))
                name = output / f"{group}.json.gz"
                with gzip.open(name, "xb", compresslevel=3) as stream:
                    stream.write(
                        encode(
                            {
                                "group": group,
                                "binding": binding(group, key),
                                "summary": summary,
                                "blocks": BLOCKS,
                                "width": WIDTH,
                                "rows": rows,
                            }
                        )
                    )
                print(
                    group,
                    "roots",
                    len(rows),
                    "maximum reference gap",
                    max(r["gap"] for r in rows),
                    flush=True,
                )


def load(folder, group, key):
    with gzip.open(folder / f"{group}.json.gz") as z:
        source = json.load(z)
    expect(
        source["group"] == group and source["binding"] == binding(group, key),
        "group binding",
    )
    expect((source["blocks"], source["width"]) == (BLOCKS, WIDTH), "replicates")
    rows = source["rows"]
    expect(
        [r["id"] for r in rows] == [[group, h, g] for h in range(3) for g in range(16)],
        "pairing",
    )
    expect(
        all(len(r["blocks"]) == BLOCKS and 0 <= r["gap"] < 1e-11 for r in rows), "audit"
    )
    return rows, source["summary"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--keys", type=Path, help="only while collecting, before reveal")
    cli.add_argument("--panel", choices=["validation", "blind", "all"], default="all")
    args = cli.parse_args()
    groups = {"all": GROUPS, "validation": GROUPS[:1], "blind": GROUPS[1:]}[args.panel]
    keys = (
        {g: (args.keys / (g + ".bin")).read_bytes() for g in groups}
        if args.keys
        else {g: k for g, k in reveal().items() if g in groups}
    )
    run(args.records, keys, args.output, args.jobs)
