# usage: python3 -BS review_first.py --records DIR [--write DIR | --retrained]
"""Check sealed records and reproduce the first-policy screen."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from audit_first import group
from collect_first import FLAGS, manifest, roots
from tables_first import report, table
from world import COUNT, HERE, TASKS, collect, require


def review(records, seeds, workers):
    collect.verify(HERE / "lock.sha256", HERE)
    collect.verify(HERE / "source.sha256", HERE)
    collect.verify(HERE / "protocol.sha256", HERE)
    inputs = roots(seeds)
    paths = [
        (records / f"{block}-{task}.gz", root, task, COUNT)
        for block, root in inputs.items()
        for task in TASKS
    ]
    require(
        {p.name for p in records.iterdir()}
        == {p.name for p, *_ in paths} | {"run.json", "sealed.sha256"},
        "archive contents",
    )
    require(
        (records / "sealed.sha256").read_text() == manifest(records), "unsealed logs"
    )
    meta = json.loads((records / "run.json").read_bytes())
    require(
        meta["lock"] == collect.digest(HERE / "lock.sha256") and meta["flags"] == FLAGS,
        "source and build identity",
    )
    require(
        1 <= meta["workers"] <= 6
        and all(
            meta[k] > 0
            for k in (
                "collect_ns",
                "build_ns",
                "controller_cpu_ns",
                "children_cpu_ns",
                "cpus",
            )
        ),
        "timing metadata",
    )
    require(
        [(b, t) for b, t, n in meta["spans"] if n > 0]
        == [(b, t) for b in inputs for t in TASKS],
        "task order",
    )
    require(1 <= workers <= 6, "audit workers")
    if workers == 1:
        audits = list(map(group, paths))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            audits = list(pool.map(group, paths))
    obs = []
    sample = {t: [] for t in TASKS}
    diagnostics = []
    for (p, _, task, _), (digest, rows, error) in zip(paths, audits, strict=True):
        sample[task].extend(rows)
        obs.append(f"{digest}  {p.stem}.jsonl")
        fits = 2 * len(rows)
        diagnostics.append(
            (
                task,
                p.stem[0],
                len(rows),
                fits,
                8 * fits,
                48 * 6 * fits,
                3 * 48 * 6 * fits,
                f"{error:.3e}",
            )
        )
    tables = report(sample, inputs["A"])
    tables["checks.tsv"] = table(
        "task block histories logs fqi_rounds decisions scores max_score_error",
        diagnostics,
    )
    tables["observations.sha256"] = "\n".join(obs) + "\n"
    tables["records.sha256"] = "".join(
        f"{collect.digest(p)}  {p.name}\n" for p in sorted(records.iterdir())
    )
    return tables


def run(args):
    if not args.write and not args.retrained:
        collect.verify(HERE / "records.sha256", args.records)
    tables = review(args.records, args.seeds, args.workers)
    if args.write:
        args.write.mkdir(exist_ok=False)
        for name, text in tables.items():
            (args.write / name).write_text(text)
    else:
        for name, text in tables.items():
            if name == "records.sha256" and args.retrained:
                continue
            require((HERE / name).read_text() == text, "changed " + name)
    print(tables["summary.tsv"], end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--seeds", type=Path, default=HERE)
    p.add_argument("--workers", type=int, default=1)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path)
    mode.add_argument("--retrained", action="store_true")
    run(p.parse_args())
