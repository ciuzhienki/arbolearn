# usage: python3 -BS collect_layout.py --records NEW_DIR
"""Build the frozen game with an explicit guard zone for each local route."""

import argparse
import hashlib
import lzma
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "matched"))
import run as matched
from design import repeat, require


def panels():
    repeat.previous.verify("layout/protocol.sha256", HERE)
    old = [*repeat.previous.panels(), *repeat.panels(), *matched.panels()]
    protocol = (HERE / "protocol.md").read_text()
    settings = (HERE.parent / "matched/development.tsv").read_text().splitlines()
    indices = dict(zip(settings[0].split("\t"), settings[-1].split("\t"), strict=True))
    require(
        (indices["horizon"], indices["evidence"], indices["quarter"])
        == ("48", "4", "3"),
        "fixed choices",
    )
    runs = []
    for name, line in zip(
        "ab", (HERE / "seeds.tsv").read_text().splitlines(), strict=True
    ):
        label, raw = line.split("\t")
        draw = bytes.fromhex(raw)
        digest = hashlib.sha256(draw).hexdigest()
        require(
            label == name
            and len(draw) == 32
            and f"{name.upper()} uses `{digest}`" in protocol,
            "blind commitment",
        )
        start = int.from_bytes(draw[:6], "big") * 65536
        require(
            all(start + 384 <= s or s + n <= start for _, s, n in old + runs), "overlap"
        )
        runs.append((name, start, 384))
    return runs


def shared(folder):
    """Use the same zone in scoring, interception, and the guard predictor."""
    game = matched.shared(folder)
    source = game.read_text().split("impl Study {", 1)[0]
    for n, old, new in (
        (1, "    fn practice(", "    #[cfg(test)]\n    fn practice("),
        (1, "    fn start(", "    #[cfg(test)]\n    fn start("),
        (1, "struct Plan {", "struct Plan {\n    zone: [usize; 8],"),
        (
            1,
            "            slots,",
            "            slots,\n            zone: array::from_fn(|i| i / 4),",
        ),
        (1, "cue == i / 4", "cue == self.zone[i]"),
        (2, "action / 4", "plan.zone[action]"),
    ):
        require(source.count(old) == n, "unexpected frozen game")
        source = source.replace(old, new)
    game.write_text(source)
    return game


def build(folder):
    repeat.previous.verify("layout/protocol.sha256", HERE)
    matched.panels()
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
        cwd=root,
        check=True,
    )
    env = dict(os.environ, LAYOUT_GAME=str(shared(folder)))
    cmd = [
        *base,
        "--extern",
        f"arbolearn={folder / 'libarbolearn.rlib'}",
        HERE / "worker.rs",
    ]
    subprocess.run([*cmd, "--test", "-o", folder / "test"], env=env, check=True)
    subprocess.run([folder / "test", "--test-threads=1"], check=True)
    subprocess.run([*cmd, "-o", folder / "layout"], env=env, check=True)
    return folder / "layout"


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS collect_layout.py --records NEW_DIR"
    )
    parser.add_argument("--records", required=True, type=Path)
    records = parser.parse_args().records.resolve()
    runs = panels()
    records.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=records.parent) as tmp:
        worker = build(Path(tmp))
        for name, first, _ in runs:
            with (
                lzma.open(records / f"{name}.tsv.xz", "xb", preset=3) as output,
                subprocess.Popen([worker, str(first)], stdout=subprocess.PIPE) as job,
            ):
                with job.stdout as stream:
                    shutil.copyfileobj(stream, output)
                if job.wait():
                    raise RuntimeError(f"collection failed in {name}")


if __name__ == "__main__":
    main()
