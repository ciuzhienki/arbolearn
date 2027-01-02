# usage: python3 -BS fresh.py --records DIR [--phase select|blind|all]
"""Replay the reuse study with frozen sources and independent seeds."""

import argparse
import hashlib
import lzma
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from sample import ROOT, RUST, digest, fingerprint

PANELS = {
    "development": (4000, 96),
    "validation": (5000, 96),
    "blind1": (6000, 384),
    "blind2": (7000, 384),
}


def sources():
    if fingerprint() != (HERE.parent / "sources.tsv").read_text():
        raise ValueError("earlier search or statistical code changed")
    names = (
        "../sources.tsv",
        "../review.py",
        "collect.rs",
        "fresh.py",
        "audit.py",
        "replay.rs",
        "protocol.md",
        "commitments.tsv",
    )
    return "".join(f"{digest(HERE / name)}\t{name}\n" for name in names)


def check(path, stage):
    if sources() != (HERE / "sources.tsv").read_text():
        raise ValueError("changed protocol or source")
    panels = tuple(PANELS)
    if stage == "select":
        panels = panels[:2]
    elif stage == "blind":
        panels = panels[2:]
        if (
            digest(HERE / "selection.tsv")
            != (HERE / "selection.sha256").read_text().split()[0]
        ):
            raise ValueError("fixed choice changed")
    seals = dict(
        row.split() for row in (HERE / "commitments.tsv").read_text().splitlines()
    )
    values = {}
    for raw in path.read_bytes().splitlines(keepends=True):
        label, seed = raw.decode().split()
        if label in values or hashlib.sha256(raw).hexdigest() != seals.get(label):
            raise ValueError("seed commitment changed")
        values[label] = int(seed)
    previous = {
        int(row.split()[1])
        for row in (HERE.parent / "seeds.tsv").read_text().splitlines()
    }
    if len(set(values.values()) | previous) != 4 + len(values):
        raise ValueError("repeated seed")
    return {panel: values[panel] for panel in panels}


def instrument(work):
    """Expose the first command of each accepted sample in a temporary copy."""
    folder = work / "reuse"
    folder.mkdir()
    for name in ("score.rs", "task.rs", "evidence.rs"):
        shutil.copyfile(HERE.parent / name, work / name)
    script = (HERE.parent / "search.rs").read_text()
    for anchor, addition in (
        ("pub struct Evidence {", "pub samples: Vec<(usize, Step, usize, bool)>,"),
        ("let mut data = empty(self.task, self.state);", "let mut samples = vec![];"),
        (
            "cost.record(a, self.task, step);",
            "samples.push((a, step, cost.used(), probe.is_some()));",
        ),
        ("online: data,", "samples,"),
    ):
        if script.count(anchor) != 1:
            raise ValueError("collector drift")
        script = script.replace(anchor, anchor + "\n" + addition)
    (work / "search.rs").write_text(script)
    shutil.copyfile(HERE / "collect.rs", folder / "collect.rs")
    return folder / "collect.rs"


def collect(records, keys, work):
    library, binary = work / "libarbolearn.rlib", work / "runner"
    subprocess.run(
        [
            *RUST,
            "--cfg",
            'feature="search"',
            "--crate-type=lib",
            "--crate-name=arbolearn",
            ROOT / "src/lib.rs",
            "-o",
            library,
        ],
        check=True,
    )
    subprocess.run(
        [*RUST, "--extern", f"arbolearn={library}", instrument(work), "-o", binary],
        check=True,
    )
    records.mkdir(parents=True, exist_ok=True)
    for panel, seed in keys.items():
        args = [binary, str(seed), *map(str, PANELS[panel])]
        with (
            (records / f"{panel}.time.tsv").open("xb") as timing,
            lzma.open(records / f"{panel}.csv.xz", "xb", preset=2) as sink,
            subprocess.Popen(args, stdout=subprocess.PIPE, stderr=timing) as proc,
        ):
            while chunk := proc.stdout.read(1 << 18):
                sink.write(chunk)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--records", type=Path)
    action.add_argument("--fingerprint", action="store_true")
    parser.add_argument("--phase", choices=("select", "blind", "all"), default="all")
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    args = parser.parse_args()
    if args.fingerprint:
        print(sources(), end="")
        return
    keys = check(args.seeds, args.phase)
    with TemporaryDirectory() as tmp:
        collect(args.records, keys, Path(tmp))
    check(args.seeds, args.phase)


if __name__ == "__main__":
    main()
