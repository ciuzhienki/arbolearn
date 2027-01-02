# usage: python3 -BS collect.py --records NEW_DIR [--summaries NEW_DIR] [--seeds FILE]
"""Fit Arbolearn skills, lock probe fractions, then run the two paired panels."""

import argparse
import hashlib
import lzma
import subprocess
import tempfile
from pathlib import Path

from common import HERE, ROOT, inventory, panels, require, sha, sources
from compare import Observation, selection
from independent import check
from plans import collect


def build(tmp, core):
    flags = ["rustc", "--edition", "2024", "-C", "opt-level=3", "-C", "codegen-units=1"]
    subprocess.run(
        [
            *flags,
            "--crate-type",
            "rlib",
            "--crate-name",
            "arbolearn",
            "--cfg",
            'feature="learning"',
            "--cfg",
            'feature="rl"',
            "--emit",
            "dep-info,link",
            "--out-dir",
            tmp,
            "src/lib.rs",
        ],
        cwd=ROOT,
        check=True,
    )
    deps = (tmp / "arbolearn.d").read_text().splitlines()[0].split(": ", 1)[1]
    require(set(deps.split()) == core, "Rust dependencies")
    cmd = [
        *flags,
        "--extern",
        f"arbolearn={tmp / 'libarbolearn.rlib'}",
        HERE / "fit.rs",
    ]
    subprocess.run([*cmd, "--test", "-o", tmp / "tests"], check=True)
    subprocess.run([tmp / "tests", "--test-threads=1"], check=True)
    exe = tmp / "fit"
    subprocess.run([*cmd, "-o", exe], check=True)
    return exe


def smoke(exe):
    data = collect(exe, "develop", 905, 2, None)
    sample = [Observation(r, None) for r in check("develop", 905, 2, data, None)]
    chosen, _ = selection(sample, sample)
    data = collect(exe, "a", 903, 2, chosen)
    tested = list(check("a", 903, 2, data, chosen))
    require(len(tested) == 8, "test cases")


def store(name, text, output):
    if output == HERE:
        require((output / name).read_bytes() == text.encode(), f"changed {name}")
    else:
        with (output / name).open("xb") as stream:
            stream.write(text.encode())


def run(exe, runs, records, output):
    samples = []
    chosen = None
    digests = ""
    for tag, first, n in runs:
        digest = hashlib.sha256()
        with lzma.open(records / f"{tag}.tsv.xz", "xb", preset=3) as stream:
            observations = []
            for text in collect(exe, tag, first, n, chosen):
                if chosen is None:
                    observations.append(
                        Observation(text.rstrip("\n").split("\t"), None)
                    )
                raw = text.encode()
                stream.write(raw)
                digest.update(raw)
            digests += f"{digest.hexdigest()}  {tag}.tsv\n"
        if chosen is None:
            samples.append(observations)
        if tag == "validate":
            chosen, tables = selection(*samples)
            for name, table in tables.items():
                store(name, table, output)
            lock = (
                inventory(output, tables)
                + f"{sha(HERE / 'source.sha256')}  source.sha256\n"
            )
            store("selection.sha256", lock, output)
            sources()
    store("streams.sha256", digests, output)
    store(
        "records.sha256",
        inventory(records, {p.name for p in records.iterdir()}),
        output,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--summaries", type=Path)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    args = parser.parse_args()
    core = sources()
    runs = panels(args.seeds)
    args.records.mkdir(parents=True, exist_ok=False)
    if args.summaries:
        args.summaries.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.records.parent) as folder:
        exe = build(Path(folder), core)
        smoke(exe)
        run(exe, runs, args.records, args.summaries or HERE)
    print("Finished development, validation, and both transfer panels")


if __name__ == "__main__":
    main()
