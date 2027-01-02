"""Compare every request, mask, switch, action, and evidence value by task."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import program as p
from run import load_controls


def split(folder):
    info = json.loads((folder / "workflow.json").read_text())
    p.require(info["source"] == p.source(), "source fingerprint")
    selections = load_controls(folder)
    p.require(
        (folder / "selected.tsv").read_bytes()
        == (p.HERE / "selected.tsv").read_bytes(),
        "different readouts",
    )
    result = [("panel", "task", "fits", "actions", "bytes", "payload")]
    for panel, root in p.roots().items():
        path = folder / (panel + ".gz")
        meta = json.loads(path.with_suffix(".json").read_text())
        p.require(meta["body"] == p.digest(path), "archive integrity")
        body = hashlib.sha256()
        parts = {task: hashlib.sha256() for task in p.m.TASKS}
        fits = dict.fromkeys(parts, 0)
        sizes = dict.fromkeys(parts, 0)
        with gzip.open(path, "rb") as f:
            for task, _, _, schedule, packet in p.jobs(panel, root, selections):
                n = sum(len(ids) for ids in schedule.values())
                size = len(packet) + 12 + 30 + 6 * 32 + 480 * n
                data = f.read(size)
                p.require(
                    len(data) == size and data.startswith(packet), "worker output"
                )
                fits[task] += n
                sizes[task] += size
                body.update(data)
                parts[task].update(data)
                clocks = 8 * (6 + 32 * n)
                p.require(len(f.read(clocks)) == clocks, "incomplete timings")
            p.require(not f.read(1), "extra worker output")
        p.require(meta["payload"] == body.hexdigest(), "panel hash")
        for task, h in parts.items():
            result.append(
                (panel, task, fits[task], 480 * fits[task], sizes[task], h.hexdigest())
            )
    return p.text(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    first = split(args.records)
    if args.compare:
        p.require(split(args.compare) == first, "replay differs")
    p.require(
        (p.HERE / "architecture.tsv").read_text() == first, "different task payloads"
    )
    print(first, end="")
