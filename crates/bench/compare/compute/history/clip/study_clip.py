# usage: python3 -BS study_clip.py --records DIR [--build DIR] [--retrained]
"""Reconstruct the clip screen and compare its records with the frozen tables."""

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import check_clip
from clip_tables import report
from collect import activity, check, digest, jobs, line, require, selection

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def manifest(paths, root):
    return "".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in sorted(paths))


def sources():
    paths = {
        HERE / name
        for name in ("protocol.md", "worker.sha256", "seeds.sha256", "rust.sha256")
    }
    return manifest(paths | set(HERE.glob("*.py")), ROOT)


def packet(worker):
    rust = (HERE / "rust.sha256").read_text()
    require(
        rust
        == manifest([ROOT / row.split("  ", 1)[1] for row in rust.splitlines()], ROOT),
        "Rust sources changed",
    )
    require((HERE / "source.sha256").read_text() == sources(), "study changed")
    seeds = HERE / "screen.seeds"
    require(
        (HERE / "seeds.sha256").read_text() == manifest([seeds], HERE), "seed mismatch"
    )
    bases = json.loads(seeds.read_text())
    check(bases)
    return {
        "source": digest(HERE / "source.sha256"),
        "worker": worker,
        "dispatch": digest(HERE / "collect.py"),
        "bases": bases,
    }


def bundle(path, binary, plan):
    path.mkdir(parents=True, exist_ok=False)
    shutil.copy2(binary, path / "worker")
    shutil.copyfile(HERE / "collect.py", path / "dispatch.py")
    (path / "plan.json").write_text(line(plan))


def metadata(folder, plan):
    files = sorted(folder.iterdir())
    require(
        [p.name for p in files] == ["screen.cost", "screen.json", "screen.jsonl.gz"],
        "archive contents",
    )
    info = json.loads(files[1].read_text())
    require(all(info[k] == v for k, v in plan.items() if k != "bases"), "metadata")
    require(
        info["plan"] == hashlib.sha256(line(plan).encode()).hexdigest(), "wrong packet"
    )
    require(
        info["data"] == digest(files[2]) and info["cost"] == digest(files[0]),
        "record digest",
    )
    require(
        all(
            type(info[k]) is int and info[k] > 0
            for k in ("elapsed", "workers", "parent", "children", "rss_kib")
        )
        and info["n"] in (12, 28, 60),
        "run totals",
    )
    require(
        len(info["stages"]) == {12: 1, 28: 2, 60: 3}[info["n"]]
        and min(info["stages"]) > 0
        and sum(info["stages"]) <= info["elapsed"],
        "phase timing",
    )
    return info, manifest(files, folder)


def review(folder, plan):
    info, archive = metadata(folder, plan)
    bases = plan["bases"]
    identity = hashlib.sha256()
    times = {"dev": [], "screen": []}
    events = []
    errors = check_clip.accounts()
    with (
        gzip.open(folder / "screen.jsonl.gz", "rt") as raw,
        (folder / "screen.cost").open() as costs,
    ):

        def read(h, lo, hi):
            panel = []
            for name, i, req in jobs(bases, h, lo, hi):
                record = next(raw)
                clock = next(costs)
                _, out = json.loads(record)
                _, _, time = json.loads(clock)
                require(
                    line([req, out]) == record and line([name, i, time]) == clock,
                    "job or timing order",
                )
                identity.update(record.encode())
                check_clip.verify(req, out, time)
                if h:
                    events.append(check_clip.mechanism(out, errors))
                times["screen" if h else "dev"].append(time)
                panel.append(out)
            return panel

        dev = read(0, 1, 12)
        choice = selection(dev)
        require(choice == info["selection"], "development selection")
        gate = None
        screen = []
        if choice["gap"] >= 0.0002:
            h = choice["period"]
            screen = read(h, 1, 16)
            gate = activity(screen, h)
            if gate["extend"]:
                screen.extend(read(h, 17, 48))
        require(
            gate == info["gate"] and len(dev) + len(screen) == info["n"],
            "wrong stopping decision",
        )
        require(not raw.read() and not costs.read(), "extra records")
    return report(dev, screen, times, choice, gate, events, errors) | {
        "records.sha256": archive,
        "observations.sha256": f"{identity.hexdigest()}  screen.jsonl\n",
    }


def execute(args):
    worker = (HERE / "worker.sha256").read_text().split()[0]
    if args.build:
        require(
            (args.build / "inputs.sha256").read_text()
            == (HERE / "rust.sha256").read_text(),
            "worker inputs",
        )
        actual = digest(args.build / "worker")
        require(args.retrained or actual == worker, "different binary")
        worker = actual
    elif args.retrained:
        worker = json.loads((args.records / "screen.json").read_text())["worker"]
    plan = packet(worker)
    if args.prepare:
        require(args.build is not None, "missing worker")
        bundle(args.prepare, args.build / "worker", plan)
        return
    if args.build and not (args.records / "screen.json").exists():
        with tempfile.TemporaryDirectory(dir=args.build) as tmp:
            path = Path(tmp) / "packet"
            bundle(path, args.build / "worker", plan)
            subprocess.run(
                [
                    sys.executable,
                    "-BS",
                    path / "dispatch.py",
                    path,
                    args.records,
                    "--workers",
                    str(args.workers),
                ],
                check=True,
            )
    tables = review(args.records, plan)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, text in tables.items():
            (args.write / name).write_text(text)
    else:
        for name, text in tables.items():
            if args.retrained and name in ("costs.tsv", "records.sha256"):
                continue
            require((HERE / name).read_text() == text, f"different {name}")
    print(tables["summary.tsv"], end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--build", type=Path)
    p.add_argument("--workers", type=int, default=1)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--retrained", action="store_true")
    mode.add_argument("--write", type=Path)
    mode.add_argument("--prepare", type=Path)
    execute(p.parse_args())
