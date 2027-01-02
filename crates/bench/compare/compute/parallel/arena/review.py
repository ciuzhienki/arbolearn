"""Verify the frozen inputs, raw inventory, selection, and results."""

import argparse
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from gather import checked, runtime_hash
from methods import HERE
from panel import collect, encode, read, sha
from summary import export
from tasks import STAGES, require

ROOT = HERE.parents[5]
SOURCES = (
    "segments/build.py",
    "segments/main.rs",
    "segments/kernel.rs",
    "segments/layout.rs",
    "segments/tests.rs",
    "recursive/rmcts.py",
    "paths/pmcts.py",
    "twice/twice.py",
    "../width/redraw/redraw.rs",
    "../width/redraw/build.py",
    "../width/prediction/build.py",
    "../width/defaults/method.rs",
)


def listing(base, files):
    return "".join(
        f"{sha(f.read_bytes())}  {f.relative_to(base)}\n" for f in sorted(files)
    ).encode()


def source_lock():
    files = [HERE / n for n in ("protocol.md", "commitments.json")]
    files.extend(HERE.glob("*.py"))
    files.extend((HERE.parent / n).resolve() for n in SOURCES)
    files.extend(ROOT.glob("src/**/*.rs"))
    return listing(ROOT, files)


def same(name, data):
    require((HERE / name).read_bytes() == data, f"{name} changed")


def frozen():
    files = source_lock()
    same("source.sha256", files)
    version = json.loads((HERE / "freeze.json").read_bytes())
    require(
        version["source"] == sha(files)
        and version["protocol"] == sha((HERE / "protocol.md").read_bytes())
        and version["runtime"] == runtime_hash(),
        "source digest",
    )
    return version


def inventory(records, stage, version):
    parts = []
    for p in records.glob(stage + "-*.json"):
        h = json.loads(p.read_bytes())
        parts.append((h["first"], p, h))
    cursor = 0
    files = []
    headers = []
    for i, path, h in sorted(parts):
        stop = h["stop"]
        file = path.with_suffix(".jsonl.gz")
        require(
            path.name == f"{stage}-{i}-{stop}.json"
            and h["stage"] == stage
            and i == cursor
            and i < stop
            and h["system"] == "Linux"
            and h["binary"] == version["workers"][h["arch"]]
            and h["runtime"] == version["runtime"]
            and h["sha256"] == sha(file.read_bytes())
            and all(
                type(h[k]) is int and h[k] > 0
                for k in ("cpu_ns", "worker_ns", "elapsed_ns", "rss_kib", "worker_kib")
            ),
            "bad interval or run header",
        )
        files.extend((path, file))
        headers.append(h)
        cursor = stop
    require(cursor == STAGES[stage], "incomplete panel")
    return files, headers


def stage_lock(reveal, files, signature, choices):
    return {
        "freeze": sha((HERE / "freeze.json").read_bytes()),
        "development": reveal,
        "choices": sha(choices),
        "files": sha(files),
        "decisions": signature,
    }


def replay(stage, salt, saved, worker):
    with tempfile.TemporaryDirectory() as directory:
        fresh = Path(directory)
        collect(worker, fresh, stage, salt, STAGES[stage])
        data, _, digest = read(fresh, stage, salt, set())
        require(digest == saved[2], "fresh decision or cost mismatch")
        for u, v in zip(data, saved[0], strict=True):
            for m, a in u.plays.items():
                b = v.plays[m]
                pairs = zip(
                    (a.value, a.ess, a.combined, a.retained, *a.policy),
                    (b.value, b.ess, b.combined, b.retained, *b.policy),
                    strict=True,
                )
                require(
                    all(abs(x - y) < 1e-7 for x, y in pairs), "fresh value or trace"
                )


def audit(records, prepare=None, salts=None, development=False, fresh=None):
    version = frozen()
    stages = ["development"] if development else list(STAGES)
    require(not records.is_symlink(), "records link")
    raw = list(records.iterdir())
    require(all(f.is_file() and not f.is_symlink() for f in raw), "raw file")
    initial = listing(records, raw)
    if prepare:
        require(salts and not prepare.exists(), "need salts and a new report directory")
        reveals = {k: (salts / k).read_text().strip() for k in stages}
    else:
        require(not development and not salts, "read-only verification")
        reveals = json.loads((HERE / "reveals.json").read_bytes())
        require(set(reveals) == set(stages), "unexpected reveal")
    seen = set()
    expected = []
    headers = []
    panels = {}
    report = {}
    for stage in stages:
        salt = checked(stage, reveals[stage])
        files, runs = inventory(records, stage, version)
        expected.extend(files)
        headers.extend(runs)
        panels[stage] = read(records, stage, salt, seen, chunks=files[1::2])
        cases, _, digest = panels[stage]
        if stage == "development":
            choices = export(panels, headers)["choices.tsv"]
            lock = stage_lock(reveals[stage], listing(records, files), digest, choices)
            if development:
                lock["sealed"] = datetime.now(UTC).isoformat()
                report["selection.json"] = encode(lock)
            else:
                actual = json.loads((HERE / "selection.json").read_bytes())
                require(
                    actual.pop("sealed") > version["sealed"] and actual == lock,
                    "selection changed",
                )
                same("choices.tsv", choices)
        if fresh:
            replay(stage, salt, panels[stage], fresh.resolve())
        print(stage, len(cases), sum(len(u.plays) for u in cases), digest, flush=True)
    require(
        set(expected) == set(raw)
        and listing(records, list(records.iterdir())) == initial,
        "raw inventory",
    )
    require(frozen() == version, "lock changed")
    report.update(export(panels, headers))
    if not development:
        report["records.sha256"] = initial
        report["reveals.json"] = encode(reveals)
        report["decisions.json"] = encode({k: p[2] for k, p in panels.items()})
    if prepare:
        prepare.mkdir()
        for name, data in report.items():
            with (prepare / name).open("xb") as f:
                f.write(data)
    else:
        for name, data in report.items():
            same(name, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--fresh", type=Path)
    cli.add_argument("--prepare", type=Path)
    cli.add_argument("--salts", type=Path)
    cli.add_argument("--development", action="store_true")
    audit(**vars(cli.parse_args()))
