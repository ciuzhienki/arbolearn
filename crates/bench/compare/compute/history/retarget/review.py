# usage: review.py --records DIR [--retrained]
"""Check one full archive and every summary. Compare new training on deterministic fields."""

import argparse
import gzip
import hashlib
import json
import math
import tempfile
import time
from itertools import chain
from pathlib import Path

from analyze import analyze, validate
from build import FLAGS
from readout import read
from run import compile_counter
from scores import tune
from targets import (
    BLIND,
    FILES,
    HERE,
    PANELS,
    digest,
    jobs,
    manifest,
    require,
    roots,
    source,
    text,
)

TIMES = {"costs.tsv": 3, "panels.tsv": 2}


def inventory(path):
    require(
        path.is_dir() and {p.name for p in path.iterdir()} == set(FILES),
        "missing or extra records",
    )
    require(
        all((path / f).is_file() and not (path / f).is_symlink() for f in FILES),
        "invalid record",
    )
    return manifest(path, FILES)


def environment(folder):
    env = json.loads((folder / "environment.json").read_text())
    require(
        env["source"] == source()
        and env["roots"] == digest(HERE / "seeds.tsv")
        and env["controls"] == digest(folder / "selected.tsv"),
        "provenance",
    )
    require(
        env["flags"] == FLAGS
        and env["workers"] == 2
        and set(env["panels"]) == set(PANELS),
        "collector",
    )
    require(
        all(
            env[k]
            for k in (
                "processor",
                "system",
                "python",
                "arch",
                "compiler",
                "synchronization",
                "contention",
            )
        ),
        "missing environment",
    )
    payload = [("panel", "bytes", "sha256")]
    times = [env["tune_seconds"], env["validation_seconds"]]
    for name in PANELS:
        body = folder / f"{name}.bin.gz"
        meta = env["panels"][name]
        require(
            meta["body"] == digest(body)
            and meta["timing"] == digest(folder / f"{name}.time.gz"),
            "wrong record bytes",
        )
        with gzip.open(body, "rb") as f:
            hashed = hashlib.sha256()
            size = 0
            while data := f.read(1 << 20):
                hashed.update(data)
                size += len(data)
        require(
            hashed.hexdigest() == meta["payload_sha256"]
            and size == meta["payload_bytes"],
            "changed training payload",
        )
        payload.append((name, size, hashed.hexdigest()))
        times.append(meta["seconds"])
    require(all(x > 0 and math.isfinite(x) for x in times), "invalid duration")
    return env, text(payload)


def panels(env, seeds, fixed):
    rows = [
        (
            "panel",
            "jobs",
            "distinct_draws",
            "fits",
            "updates",
            "used_labels",
            "online_rows",
            "target_rows",
            "average_pushes",
            "score_rows",
            "selection_starts",
            "elapsed_s",
            "tune_or_validation_s",
        )
    ]
    for panel, root in seeds.items():
        count = fits = steps = labels = reads = scored = 0
        for job in jobs(panel, root, fixed):
            count += 1
            end = {}
            for v, i, t, rules in job.reads():
                end[v, i] = t
                reads += len(rules)
                scored += len(rules) * job.rows
            fits += len(end)
            steps += sum(end.values())
            labels += sum(30 * v * t for (v, _), t in end.items())
        rows.append(
            (
                panel,
                count,
                90 * 672 * count,
                fits,
                steps,
                labels,
                30 * steps,
                20 * (fits + steps // 28),
                9 * reads,
                scored,
                scored if panel == "development" else 0,
                env["panels"][panel]["seconds"],
                ""
                if panel in BLIND
                else env[
                    "tune_seconds" if panel == "development" else "validation_seconds"
                ],
            )
        )
    return text(rows)


def determinism(name, body):
    if name not in TIMES:
        return body
    header, *rows = body.splitlines()
    return header, [row.split("\t")[: -TIMES[name]] for row in rows]


def check(folder, fresh=False, export=None):
    start = time.perf_counter()
    inventory_before = inventory(folder)
    if not fresh and export is None:
        require(
            inventory_before == (HERE / "records.sha256").read_text(),
            "archive checksum",
        )
    env, payload = environment(folder)
    seeds = roots()
    with tempfile.TemporaryDirectory() as tmp:
        counter = Path(tmp) / "count"
        compile_counter(counter)

        def entries(name, controls):
            yield from read(folder, name, seeds[name], controls, counter)
            print(
                f"Checked {name} after {time.perf_counter() - start:.2f} seconds.",
                flush=True,
            )

        controls, development, locked = tune(entries("development", {}))
        require(locked == (folder / "selected.tsv").read_text(), "development choice")
        out = {
            "payload.tsv": payload,
            "records.sha256": inventory_before,
            "development.tsv": development,
            "selected.tsv": locked,
            "validation.tsv": validate(entries("validation", controls), controls),
            "panels.tsv": panels(env, seeds, controls),
        }
        out.update(
            analyze(chain.from_iterable(entries(p, controls) for p in BLIND), controls)
        )
    require(
        inventory(folder) == inventory_before and source() == env["source"],
        "changed inputs",
    )
    if export is None:
        for name, body in out.items():
            if fresh and name == "records.sha256":
                continue
            original = (HERE / name).read_text()
            if fresh:
                require(
                    determinism(name, original) == determinism(name, body),
                    f"changed {name}",
                )
            else:
                require(body == original, f"changed {name}")
        print(
            f"Verified {len(out) - int(fresh)} summaries in {time.perf_counter() - start:.2f} seconds."
        )
    else:
        export.mkdir(parents=True, exist_ok=True)
        require(not any(export.iterdir()), "nonempty export")
        for name, body in out.items():
            with (export / name).open("x") as f:
                f.write(body)
        print(f"Rebuilt {len(out)} files in {time.perf_counter() - start:.2f} seconds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    try:
        check(args.records, args.retrained)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
