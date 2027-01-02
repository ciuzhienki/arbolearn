"""Check complete records or recompute the two opened panels."""
# usage: review.py --records DIR [--repeat WORKER | --prepare DIR --salts DIR [--development]]

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from gather import checked, collect, encode, runtime, sha
from ledger import read
from plans import HERE
from plant import STAGES, require
from summary import export, pick

ROOT = HERE.parents[5]
SOURCES = (
    "segments/build.py",
    "paths/pmcts.py",
    "../width/redraw/redraw.rs",
    "../width/redraw/build.py",
    "../width/prediction/build.py",
    "../width/defaults/method.rs",
)


def listing(root, files):
    return "".join(
        f"{sha(p.read_bytes())}  {p.relative_to(root)}\n" for p in sorted(files)
    ).encode()


def source_lock():
    paths = [HERE / p for p in ("protocol.md", "commitments.json", "main.rs")]
    paths.extend(HERE.glob("*.py"))
    paths.extend((HERE.parent / p).resolve() for p in SOURCES)
    paths.extend(ROOT.glob("src/**/*.rs"))
    return listing(ROOT, paths)


def same(name, content):
    require(content == (HERE / name).read_bytes(), name + " changed")


def frozen():
    files = source_lock()
    same("source.sha256", files)
    lock = json.loads((HERE / "freeze.json").read_bytes())
    require(
        lock["source"] == sha(files)
        and lock["runtime"] == runtime()
        and lock["protocol"] == sha((HERE / "protocol.md").read_bytes()),
        "study changed",
    )
    return lock


def inventory(folder, stage, lock):
    headers = []
    raw = []
    parts = []
    for p in folder.glob(stage + "-*.json"):
        h = json.loads(p.read_bytes())
        headers.append(h)
    headers.sort(key=lambda x: x["first"])
    cursor = 0
    selection = (
        sha((HERE / "selection.json").read_bytes()) if stage == "validation" else None
    )
    for h in headers:
        a, b = h["first"], h["stop"]
        header = folder / f"{stage}-{a}-{b}.json"
        body = header.with_suffix(".jsonl.gz")
        require(
            type(a) is type(b) is int
            and a == cursor
            and a < b <= STAGES[stage]
            and h["stage"] == stage
            and h["system"] == "Linux"
            and h["arch"] == "x86_64"
            and h["runtime"] == lock["runtime"]
            and h["worker"] == lock["worker"]
            and h["freeze"] == sha((HERE / "freeze.json").read_bytes())
            and h["selection"] == selection
            and all(
                type(h[k]) is int and h[k] > 0
                for k in ("elapsed_ns", "cpu_ns", "worker_ns", "rss_kib", "worker_kib")
            )
            and h["sha256"] == sha(body.read_bytes())
            and header.read_bytes() == encode(h),
            "archive interval",
        )
        cursor = b
        raw.extend([header, body])
        parts.append((a, b, body))
    require(cursor == STAGES[stage], "missing " + stage + " archive")
    return raw, headers, parts


def audit(folder, prepare=None, salts=None, development=False):
    lock = frozen()
    stages = ("development",) if development else tuple(STAGES)
    require(folder.is_dir() and not folder.is_symlink(), "need a full record directory")
    raw = list(folder.iterdir())
    require(all(f.is_file() and not f.is_symlink() for f in raw), "record links")
    before = listing(folder, raw)
    if prepare:
        require(salts and not prepare.exists(), "need salts and an empty destination")
        reveals = {s: (salts / s).read_text().strip() for s in stages}
    else:
        require(not salts and not development, "archive review needs both panels")
        reveals = json.loads((HERE / "reveals.json").read_bytes())
        require(set(reveals) == set(stages), "invalid reveals")
    files, headers, panels, results = [], [], {}, {}
    seen = set()
    for stage in stages:
        salt = checked(stage, reveals[stage])
        entries, runs, parts = inventory(folder, stage, lock)
        files.extend(entries)
        headers.extend(runs)
        trials, digest = read(parts, salt)
        unique = {t.case.key for t in trials}
        require(len(unique) == STAGES[stage] and not unique & seen, "reused block")
        seen.update(unique)
        panels[stage] = trials
        if stage == "development":
            choices = pick(trials)[1]
            selection = {
                "freeze": sha((HERE / "freeze.json").read_bytes()),
                "development": reveals[stage],
                "choices": sha(choices),
                "files": sha(listing(folder, entries)),
                "decisions": digest,
            }
            if development:
                selection["sealed"] = datetime.now(UTC).isoformat()
                results["selection.json"] = encode(selection)
            else:
                saved = json.loads((HERE / "selection.json").read_bytes())
                require(
                    saved.pop("sealed") > lock["sealed"] and saved == selection,
                    "development choice",
                )
                same("choices.tsv", choices)
        else:
            results["decisions.json"] = encode(
                {"development": selection["decisions"], "validation": digest}
            )
        print(stage, len(trials), digest, flush=True)
    require(
        set(files) == set(raw) and listing(folder, folder.iterdir()) == before,
        "extra or altered records",
    )
    results.update(export(panels, headers))
    if not development:
        results["records.sha256"] = before
        results["reveals.json"] = encode(reveals)
    require(frozen() == lock, "lock changed")
    if prepare:
        prepare.mkdir()
        for name, data in results.items():
            with (prepare / name).open("xb") as stream:
                stream.write(data)
    else:
        for name, data in results.items():
            same(name, data)


def repeat(worker, dest):
    lock = frozen()
    dest.mkdir()
    reveals = json.loads((HERE / "reveals.json").read_bytes())
    digests = json.loads((HERE / "decisions.json").read_bytes())
    panels = {}
    for stage, count in STAGES.items():
        salt = checked(stage, reveals[stage])
        body = dest / (stage + ".jsonl.gz")
        collect(worker, body, salt, 0, count)
        panels[stage], digest = read([(0, count, body)], salt)
        require(digests[stage] == digest, "changed decision or cost")
        print(stage, digest, flush=True)
    for name, data in export(panels, []).items():
        if name not in ("runs.tsv", "cost.tsv"):
            same(name, data)
    require(lock == frozen(), "source changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--repeat", type=Path)
    cli.add_argument("--prepare", type=Path)
    cli.add_argument("--salts", type=Path)
    cli.add_argument("--development", action="store_true")
    a = cli.parse_args()
    if a.repeat:
        require(
            not (a.prepare or a.salts or a.development),
            "repeat uses the published panel salts",
        )
        repeat(a.repeat.resolve(), a.records)
    else:
        audit(a.records, a.prepare, a.salts, a.development)
