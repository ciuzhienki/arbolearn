"""Review exact site records and verify the deterministic output of an independent run."""

import argparse
import gzip
import hashlib
import json
import math
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import collect_sites
import site_data as sd
import site_effects as se
import verify_sites
from site_data import (
    BLIND,
    BUDGETS,
    FILES,
    HERE,
    METHODS,
    PANELS,
    digest,
    require,
    text,
)

VARIABLE = {"panels.tsv", "costs.tsv", "records.sha256"}


def inventory(folder):
    require(
        folder.is_dir() and {p.name for p in folder.iterdir()} == set(FILES),
        "incomplete or extra records",
    )
    require(
        all((folder / p).is_file() and not (folder / p).is_symlink() for p in FILES),
        "bad record type",
    )
    return sd.manifest(folder, FILES)


def check_environment(folder, env):
    require(
        env["flags"] == sd.FLAGS
        and env["workers"] == 1
        and env["source_sha256"] == sd.fingerprint()
        and env["seeds_sha256"] == digest(HERE / "seeds.tsv")
        and env["fixed_sha256"] == digest(folder / "selected.tsv"),
        "changed run inputs",
    )
    require(
        set(env["panels"]) == set(PANELS)
        and all(env[k] for k in ("arch", "system", "compiler", "python")),
        "missing provenance",
    )
    payload = [("panel", "payload_sha256")]
    times = [env["validation"], env["selection"]]
    for panel, n in PANELS.items():
        item = env["panels"][panel]
        body = folder / f"{panel}.bin.gz"
        require(item["compressed"] == digest(body), "compressed data changed")
        with gzip.open(body) as f:
            got = hashlib.file_digest(f, "sha256").hexdigest()
        require(item["payload"] == got, "wrong payload")
        collect_sites.check_profile(panel, item["components"], 2 * n)
        require(item["worker"] <= item["collection"], "invalid worker clock")
        times.extend(item[k] for k in ("worker", "collection"))
        payload.append((panel, got))
    require(all(t > 0 and math.isfinite(t) for t in times), "bad duration")
    return text(payload)


def donor_labels(budget, design):
    require(8 <= design < 24, "donor must adapt")
    last = budget // 28 * (2 - ((design - 8) // 4) % 2)
    return (budget - last) * 18


def panels(env, fixed):
    result = [
        (
            "panel",
            "laws",
            "generated_labels",
            "distinct_uniforms",
            "charged_labels",
            "schedules",
            "policies",
            "planned_actions",
            "evaluated_starts",
            "tape_seconds",
            "worker_seconds",
            "collection_seconds",
            "checks_seconds",
        )
    ]
    for p, count in PANELS.items():
        item = env["panels"][p]
        n = 2 * count
        generated = n * 21 * 160 * 18
        dev = p == "development"
        labels = n * sum(
            25 * b * 18
            if dev
            else len(METHODS) * b * 18 + 2 * donor_labels(b, fixed[b].adaptive)
            for b in BUDGETS
        )
        stats = item["components"]
        allocations = sum(s[0] for s in stats[1:])
        policies = sum(s[2] for s in stats[1:])
        checks = (
            env["selection"] if dev else env["validation"] if p == "validation" else 0.0
        )
        result.append(
            (
                p,
                n,
                generated * (1 if dev else 3),
                generated * (1 if dev else 2),
                labels,
                allocations,
                policies,
                policies * 42 * 18,
                policies * 252,
                sum(stats[0][1:]) / 1e9,
                item["worker"],
                item["collection"],
                checks,
            )
        )
    return text(result)


def costs(env, fixed):
    result = [
        (
            "sweeps",
            "method",
            "design",
            "planner",
            "primary_labels",
            "donor_labels",
            "batches",
            "selection_actions",
            "planning_actions",
            "policy_bytes",
            "choose_ns",
            "plan_ns",
            "score_ns",
        )
    ]
    n = sum(2 * PANELS[k] for k in BLIND)
    for j, b in enumerate(BUDGETS):
        for i, (m, (d, s)) in enumerate(zip(METHODS, fixed[b].methods(), strict=True)):
            times = [
                env["panels"][p]["components"][1 + j * len(METHODS) + i] for p in BLIND
            ]
            mean = [sum(t[k] for t in times) / n for k in (1, 3, 4)]
            batches = 7 if 4 <= d < 24 else 0
            backups = 7 * 21 * 18 if 8 <= d < 24 and (d - 8) % 4 in (1, 2) else 0
            extra = donor_labels(b, d) if m in ("D", "X") else 0
            result.append(
                (b, m, d, s, 18 * b, extra, batches, backups, 42 * 18, 252, *mean)
            )
    return text(result)


def check(rows):
    for row in rows:
        if row.job.index == 0:
            verify_sites.verify(row)
        yield row


def repeat(env, roots, locked):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "sites"
        sd.build(exe)
        for name, root in roots.items():
            out = Path(tmp) / f"{name}.bin"
            collect_sites.run(
                exe, out, name, root, None if name == "development" else locked
            )
            require(
                digest(out) == env["panels"][name]["payload"], "replay changed output"
            )
            out.unlink()
            print("Replayed", name, flush=True)


def audit(folder, *, fresh=False, export=None, replay=False):
    start = time.perf_counter()
    original = inventory(folder)
    if not fresh and export is None:
        require(original == (HERE / "records.sha256").read_text(), "changed archive")
    env = json.loads((folder / "environment.json").read_text())
    result = {"records.sha256": original, "payload.tsv": check_environment(folder, env)}
    roots = sd.roots()
    fixed, dev, lock = sd.tune(
        check(sd.read(folder, "development", roots["development"]))
    )
    require(lock == (folder / "selected.tsv").read_text(), "changed choices")
    result.update(
        {
            "development.tsv": dev,
            "selected.tsv": lock,
            "panels.tsv": panels(env, fixed),
            "costs.tsv": costs(env, fixed),
        }
    )
    groups = defaultdict(se.Pool)
    validation = defaultdict(se.Pool)
    for panel in ("validation", *BLIND):
        target = groups if panel in BLIND else validation
        for row in check(sd.read(folder, panel, roots[panel], fixed)):
            target[row.job.family, row.budget].append(row)
        print(
            f"Checked through {panel} in {time.perf_counter() - start:.2f} seconds.",
            flush=True,
        )
    result["validation.tsv"] = se.validation(validation)
    result.update(se.summaries(groups))
    if replay:
        repeat(env, roots, fixed)
    require(
        inventory(folder) == original and sd.fingerprint() == env["source_sha256"],
        "inputs changed",
    )
    if export is None:
        for name, body in result.items():
            if not (fresh and name in VARIABLE):
                require((HERE / name).read_text() == body, f"changed summary {name}")
    else:
        export.mkdir(parents=True, exist_ok=True)
        require(not any(export.iterdir()), "use an empty export directory")
        for name, body in result.items():
            with (export / name).open("x") as f:
                f.write(body)
    print(
        f"Checked {sum(PANELS.values()) * 2} laws in {time.perf_counter() - start:.2f} seconds."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fresh", action="store_true")
    group.add_argument("--export", type=Path)
    args = parser.parse_args()
    audit(args.records, fresh=args.fresh, export=args.export, replay=args.replay)
