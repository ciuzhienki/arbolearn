"""Reuse the frozen menu collector with distinct keys in a temporary source tree."""

import argparse
import importlib
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "gradients"


@contextmanager
def panels():
    """Keep the five earlier bindings and the new ones entirely separate."""
    if "collect" in sys.modules or "records" in sys.modules:
        raise RuntimeError("start a fresh collector process")
    with TemporaryDirectory(prefix="arbolearn-menus-") as tmp:
        root = Path(tmp)
        src = root / "gradients"
        src.mkdir()
        for name in ("collect.py", "records.py", "gradient.py"):
            shutil.copyfile(PREVIOUS / name, src / name)
        for name in ("protocol.md", "collection.sha256", "commitments.sha256"):
            shutil.copyfile(HERE / name, src / name)
        if (HERE / "reveal.txt").is_file():
            shutil.copyfile(HERE / "reveal.txt", src / "reveal.txt")
        for section in ("boards", "drawset"):
            (root / section).mkdir()
        board = HERE.parent / "boards"
        paths = ["source.sha256"]
        for line in (board / paths[0]).read_text(encoding="ascii").splitlines():
            _, name = line.split("  ", 1)
            paths.append(name)
        for name in paths:
            dst = (root / "boards" / name).resolve()
            if dst.parent not in (root / "boards", root / "drawset"):
                raise ValueError("unexpected service source path")
            shutil.copyfile(board / name, dst)
        sys.path.insert(0, str(src))
        api = importlib.import_module("records")
        service = importlib.import_module("collect")
        if api.HERE != src or service.HERE != src:
            raise ValueError("unexpected collector")
        yield api, service


def collect(args):
    with panels() as (api, service):
        if args.keys:
            seeds = {g: (args.keys / (g + ".bin")).read_bytes() for g in args.groups}
        else:
            seeds = api.reveal()
        binary = shutil.which("katago")
        if not binary or service.checksum(args.model) != service.MODEL:
            raise ValueError("KataGo binary and matching b6c96 checkpoint required")
        for group in args.groups:
            key = seeds[group]
            service.collect(
                group,
                key,
                Path(binary),
                args.model.resolve(),
                args.tuning.resolve(),
                args.work.resolve(),
                args.records,
            )
            api.read(args.records, group, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("records", "model", "tuning", "work"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--keys", type=Path)
    parser.add_argument(
        "groups", nargs="+", choices=("validation", "a0", "a1", "b0", "b1")
    )
    collect(parser.parse_args())
