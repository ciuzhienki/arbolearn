"""Record validation before either test panel. Refuse to replace an existing collection."""

import argparse
import gzip
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from account import parse, tune
from report import tables
from scope import (
    HERE,
    PANELS,
    ROOT,
    TASKS,
    base,
    build,
    check,
    earlier,
    open_keys,
    schedule,
    sha,
    sources,
)


def trial(worker, inputs, job, centers, *, old=False):
    panel, _, task, (seed, *seeds) = job
    repeats = 16 if old or panel == "validation" else 4
    path = inputs["stations" if task == "stations" else panel]
    mode = "history" if old else "paired"
    command = [
        worker,
        path,
        task,
        str(seed),
        str(repeats),
        mode,
        *map(str, seeds),
        *map(str, centers[task]),
    ]
    data = subprocess.check_output(command, text=True, cwd=ROOT)
    return {"job": job, "rows": data.splitlines()}


def save(folder, name, header, entries):
    path = folder / (name + ".jsonl.gz")
    with (
        path.open("xb") as out,
        gzip.GzipFile(
            filename="", fileobj=out, mode="wb", mtime=0, compresslevel=6
        ) as archive,
    ):
        for row in (header, *entries):
            archive.write(
                (
                    json.dumps(
                        row, sort_keys=True, separators=(",", ":"), allow_nan=False
                    )
                    + "\n"
                ).encode("ascii")
            )
    print(name, len(entries), path.stat().st_size, sha(path), flush=True)


# The first collection completed before the LiveStages report key was corrected.
COLLECTOR = "7684e675e3fbeddf3a054abe5b5e67f4ee9834f995ce339c5982526510f441db"


def load(folder, name, schedule, *, exact=False):
    with gzip.open(folder / (name + ".jsonl.gz"), "rt", encoding="ascii") as f:
        meta, *entries = map(json.loads, f)
    check(sha(HERE / "collector.sha256") == COLLECTOR, "wrong historical receipt")
    check(
        meta["name"] == name
        and meta["host"]["sources"] in {COLLECTOR, sha(HERE / "sources.sha256")},
        "unexpected name or source",
    )
    check(
        meta["host"]["pinned"] == 1 and meta["inputs"]["stations"] == base.WEIGHT,
        "wrong host or model",
    )
    for key in ("worker", "library"):
        check(len(bytes.fromhex(meta["host"][key])) == 32, "missing binary identity")
    jobs = [
        parse(record, job, history=name == "history", exact=exact)
        for record, job in zip(entries, schedule, strict=True)
    ]
    return meta, entries, jobs


def put(path, data, check_only):
    if check_only:
        check(path.read_text() == data, f"changed result in {path}")
    else:
        with path.open("x", encoding="ascii") as f:
            f.write(data)


def collect(args):
    stamp = sources()
    folder = args.records
    folder.mkdir(parents=True, exist_ok=False)
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as name:
        work = Path(name)
        inputs = base.prepare(work, args.boards, args.weights, PANELS)
        worker, host = build(work)
        check(host["pinned"] == 1, "pin the collection to one CPU")
        hashes = {k: sha(v) for k, v in inputs.items()}
        choices = {t: [1 << 24] * 3 for t in TASKS}
        head = {"host": host, "inputs": hashes}

        def run(name, jobs):
            raw = [
                trial(worker, inputs, j, choices, old=name == "history") for j in jobs
            ]
            save(folder, name, {**head, "name": name, "centers": choices}, raw)
            return load(folder, name, jobs)[2]

        initial = run("validation", schedule(open_keys(PANELS[:1], args.keys)))
        choices, text = tune(initial)
        put(folder / "anchors.tsv", text, False)
        print(text, flush=True)
        # Read back the locked multipliers before opening either held-out key.
        check((folder / "anchors.tsv").read_text() == text, "unexpected choices")
        jobs = schedule(open_keys(PANELS, args.keys))
        for panel in PANELS[1:]:
            run(panel, [j for j in jobs if j[0] == panel])
        run("history", earlier())
        check(sources() == stamp, "collector changed")
        put(args.output / "anchors.tsv", text, False)
        outputs = verify(folder, args.keys, folder / "anchors.tsv")[0]
        for name, content in outputs.items():
            put(args.output / name, content, False)


def verify(folder, keys, rates):
    ordered = schedule(open_keys(PANELS, keys))
    host = None
    jobs = []
    data = []
    centers = {t: [1 << 24] * 3 for t in TASKS}
    for panel in (*PANELS, "history"):
        batch = (
            earlier() if panel == "history" else [j for j in ordered if j[0] == panel]
        )
        h, raw, stats = load(folder, panel, batch, exact=True)
        if host is None:
            host = h["host"], h["inputs"]
            check(
                set(h["inputs"]) == {*PANELS, "stations"}
                and len(set(h["inputs"].values())) == 4,
                "panels or model duplicated",
            )
        check((h["host"], h["inputs"]) == host, "inconsistent collection")
        check(h["centers"] == centers, "incorrect fixed controls")
        data.extend((entry, centers, panel == "history") for entry in raw)
        if panel == "validation":
            centers, text = tune(stats)
            check(
                rates.read_text() == text
                and (folder / "anchors.tsv").read_text() == text,
                "validation choices changed",
            )
        if panel == "history":
            old = {(j[0], j[1]): result for j, result in zip(batch, stats, strict=True)}
        else:
            jobs.extend(stats)
    return tables(jobs, centers, old), data, host[1]


def stable(entry):
    result = []
    for line in entry["rows"]:
        if line.startswith("CLOCK "):
            fields = line.split()
            fields[4] = "timer"
            line = " ".join(fields)
        result.append(line)
    return result


def review(args):
    signature = sources()
    data, saved, hashes = verify(args.records, args.keys, HERE / "anchors.tsv")
    root = HERE / "tables"
    check({f.name for f in root.iterdir()} == set(data), "wrong result set")
    for name, text in data.items():
        put(root / name, text, True)
    if args.replay:
        with TemporaryDirectory() as name:
            work = Path(name)
            inputs = base.prepare(work, args.boards, args.weights, PANELS)
            check(
                {k: sha(v) for k, v in inputs.items()} == hashes, "changed menu files"
            )
            worker, _ = build(work, tests=True)
            for saved_entry, choices, old in saved:
                job = saved_entry["job"]
                current = trial(worker, inputs, job, choices, old=old)
                parse(current, job, history=old)
                check(
                    stable(current) == stable(saved_entry),
                    f"non-clock mismatch for {job[:3]}",
                )
        print("Reproduced all non-clock fields of", len(saved), "jobs")
    check(sources() == signature, "sources changed during verification")
    print("Verified", len(data), "tables and all validation choices")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--check", action="store_true")
    cli.add_argument("--records", type=Path, default=HERE / "records")
    cli.add_argument("--keys", type=Path)
    cli.add_argument("--weights", type=Path, default=base.NEURAL)
    cli.add_argument("--boards", type=Path, default=base.GO)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    if args.check:
        review(args)
    elif args.replay:
        cli.error("--replay requires --check")
    else:
        collect(args)


if __name__ == "__main__":
    main()
