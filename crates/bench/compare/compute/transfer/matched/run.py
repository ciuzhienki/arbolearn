# usage: python3 -BS run.py --records NEW_DIR
"""Rebuild the matched game in a temporary directory and repeat all four panels."""

import argparse
import csv
import lzma
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from design import HERE, HORIZONS, POLICIES, TRUST, panels, repeat, variants


def shared(folder):
    """Keep the frozen game's methods verbatim and provide a different policy menu."""
    source = (TRUST / "worker.rs").read_text()
    parts = source[source.index("#[path") : source.index("struct Study {")]
    parts += (
        "impl Study {\n"
        + source[source.index("    fn history(") : source.index("fn parse(")]
    )
    sub = folder / "trust"
    sub.mkdir()
    for name in ("world.rs", "policy.rs"):
        shutil.copyfile(HERE.parent / name, folder / name)
    shutil.copyfile(TRUST / "tests.rs", sub / "tests.rs")
    game = sub / "game.rs"
    game.write_text(parts)
    return game


def build(folder):
    panels("develop")
    root = repeat.previous.ROOT
    repeat.previous.verify("core.sha256", root)
    base = ["rustc", "--edition", "2024", "-C", "opt-level=3", "-C", "codegen-units=1"]
    subprocess.run(
        [
            *base,
            "--crate-type",
            "rlib",
            "--crate-name",
            "arbolearn",
            "--cfg",
            'feature="learning"',
            "--cfg",
            'feature="rl"',
            "--out-dir",
            folder,
            "src/lib.rs",
        ],
        check=True,
        cwd=root,
    )
    env = dict(os.environ, MATCHED_GAME=str(shared(folder)))
    cmd = [
        *base,
        "--extern",
        f"arbolearn={folder / 'libarbolearn.rlib'}",
        HERE / "menu.rs",
    ]
    subprocess.run([*cmd, "--test", "-o", folder / "test"], env=env, check=True)
    subprocess.run([folder / "test", "--test-threads=1"], check=True)
    subprocess.run([*cmd, "-o", folder / "matched"], env=env, check=True)
    return folder / "matched"


def gather(worker, records, panel, choices, selected):
    name, first, count = panel
    phase = name if name in ("develop", "validate") else "blind"
    args = [worker, phase, str(first), str(count)]
    for h in HORIZONS:
        args.append(
            ",".join(f"{p}.{k}" for p, k in variants(name, h, choices, selected))
        )
    with (
        lzma.open(records / f"{name}.tsv.xz", "xb", preset=3) as output,
        subprocess.Popen(args, stdout=subprocess.PIPE) as job,
    ):
        with job.stdout as stream:
            shutil.copyfileobj(stream, output)
        if job.wait():
            raise RuntimeError(f"collection failed in {name}")


def collect(worker, records, stage):
    runs = panels("all" if stage == "blind" else stage)
    choices = {}
    selected = {}
    if stage != "develop":
        with (HERE / "development.tsv").open() as data:
            choices = {
                int(r["horizon"]): {n: int(r[n]) for n in POLICIES}
                for r in csv.DictReader(data, delimiter="\t")
            }
    if stage in ("blind", "all"):
        with (HERE / "selection.tsv").open() as data:
            selected = {
                int(r["horizon"]): r["selected"]
                for r in csv.DictReader(data, delimiter="\t")
            }
    for panel in runs:
        name = panel[0]
        phase = "blind" if name in ("a", "b") else name
        if stage in ("all", phase):
            gather(worker, records, panel, choices, selected)


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS run.py --records DIR [--stage develop|validate|blind|all]"
    )
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument(
        "--stage", choices=("develop", "validate", "blind", "all"), default="all"
    )
    args = parser.parse_args()
    records = args.records.resolve()
    records.mkdir(parents=True, exist_ok=args.stage in ("validate", "blind"))
    with tempfile.TemporaryDirectory(dir=records.parent) as scratch:
        worker = build(Path(scratch))
        collect(worker, records, args.stage)


if __name__ == "__main__":
    main()
