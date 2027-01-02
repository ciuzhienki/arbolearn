# usage: python3 -BS repeat.py --records NEW_DIR
"""Repeat the destination trust experiment with a frozen source tree."""

import argparse
import hashlib
import lzma
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
import collect as previous

PILOT = (("develop", 7610000, 32), ("validate", 7620000, 96))


def verify(filename):
    return previous.verify("trust/" + filename, HERE)


def panels(stage="all"):
    previous.verify("protocol.sha256")
    verify("protocol.sha256")
    if stage == "develop":
        return PILOT[:1]
    verify("development.sha256")
    if stage == "validate":
        return PILOT
    verify("selection.sha256")
    protocol = (HERE / "protocol.md").read_text()
    runs = list(PILOT)
    for name, line in zip(
        "ab", (HERE / "seeds.tsv").read_text().splitlines(), strict=True
    ):
        label, raw = line.split("\t")
        draw = bytes.fromhex(raw)
        digest = hashlib.sha256(draw).hexdigest()
        if (
            label != name
            or len(draw) != 32
            or f"{name.upper()} uses `{digest}`" not in protocol
        ):
            raise ValueError("blind commitment")
        runs.append((name, int.from_bytes(draw[:6], "big") * 65536, 384))
    occupied = list(previous.panels())
    for entry in runs:
        _, first, n = entry
        if any(first < s + k and first + n > s for _, s, k in occupied):
            raise ValueError("seed collision")
        occupied.append(entry)
    return runs


def gather(worker, records, panel, settings):
    label, base, n = panel
    kind = label if label in ("develop", "validate") else "blind"
    args = [worker, kind, str(base), str(n)]
    if kind != "develop":
        args.extend(str(x) for h in (12, 48) for x in settings[h][:2])
    with (
        lzma.open(records / f"{label}.tsv.xz", "xb", preset=3) as output,
        subprocess.Popen(args, stdout=subprocess.PIPE) as job,
    ):
        with job.stdout as stream:
            shutil.copyfileobj(stream, output)
        if job.wait():
            raise RuntimeError(f"collection failed in {label}")


def build(folder):
    previous.verify("core.sha256", previous.ROOT)
    opts = ["rustc", "--edition", "2024", "-C", "opt-level=3", "-C", "codegen-units=1"]
    core = [
        *opts,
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
    ]
    subprocess.run(core, check=True, cwd=previous.ROOT)
    worker = folder / "trust"
    cmd = [
        *opts,
        "--extern",
        f"arbolearn={folder / 'libarbolearn.rlib'}",
        HERE / "worker.rs",
    ]
    subprocess.run([*cmd, "--test", "-o", folder / "test"], check=True)
    subprocess.run([folder / "test", "--test-threads=1"], check=True)
    subprocess.run([*cmd, "-o", worker], check=True)
    return worker


def main():
    parser = argparse.ArgumentParser(usage="python3 -BS repeat.py --records NEW_DIR")
    parser.add_argument("--records", type=Path, required=True)
    records = parser.parse_args().records.resolve()
    runs = panels()
    grid = (HERE / "development.tsv").read_text().splitlines()[1:]
    settings = {
        int(row[0]): tuple(map(int, row[1:])) for row in (s.split("\t") for s in grid)
    }
    records.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory(dir=records.parent) as tmp:
        worker = build(Path(tmp))
        for run in runs:
            gather(worker, records, run, settings)


if __name__ == "__main__":
    main()
