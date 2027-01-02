"""Review exact scale records and verify the deterministic output of an independent run."""

import argparse
import gzip
import hashlib
import json
import math
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import collect_scale
import scale_data as sd
import scale_effects as se
import verify_scale
from scale_data import (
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
        collect_scale.check_profile(panel, item["components"], 2 * n)
        require(item["worker"] <= item["collection"], "invalid worker clock")
        times.extend(item[k] for k in ("worker", "collection"))
        payload.append((panel, got))
    require(all(t > 0 and math.isfinite(t) for t in times), "bad duration")
    return text(payload)


def panels(env):
    result = [
        (
            "panel",
            "laws",
            "generated_labels",
            "distinct_uniforms",
            "purchased_original",
            "purchased_smooth",
            "separate_fits",
            "policies",
            "planned_actions",
            "evaluated_starts",
            "sample_sec",
            "design_sec",
            "oracle_sec",
            "retrieve_sec",
            "fit_sec",
            "score_sec",
            "worker_sec",
            "collection_sec",
            "checks_sec",
        )
    ]
    for p, count in PANELS.items():
        item = env["panels"][p]
        n = 2 * count
        generated = n * 21 * 80 * 18
        charged = n * sum(BUDGETS) * 18
        stats = item["components"]
        fits = sum(s[0] for s in stats[1:])
        policies = sum(s[2] for s in stats[1:])
        checks = (
            env["selection"]
            if p == "development"
            else env["validation"]
            if p == "validation"
            else 0.0
        )
        result.append(
            (
                p,
                n,
                2 * generated,
                generated,
                charged,
                charged,
                fits,
                policies,
                policies * 42 * 18,
                policies * 252,
                *(x / 1e9 for x in stats[0][1:]),
                sum(s[1] for s in stats[1:]) / 1e9,
                sum(s[3] for s in stats[1:]) / 1e9,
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
            "candidate",
            "labels",
            "widths",
            "bump_scores",
            "planning_actions",
            "packed_bytes",
            "fit_ns",
            "score_ns",
            "smooth_fit_ns",
            "smooth_score_ns",
        )
    ]
    n = sum(2 * PANELS[k] for k in BLIND)
    for j, b in enumerate(BUDGETS):
        for i, (m, k) in enumerate(zip(METHODS, fixed[b], strict=True)):
            mean = []
            for phase in (0, 1):
                offset = 1 + (2 * phase + j) * len(METHODS) + i
                timings = [env["panels"][p]["components"][offset] for p in BLIND]
                mean.extend(sum(x[v] for x in timings) / n for v in (1, 3))
            widths = 0 if k < 9 else 1 if k < 45 else 4
            result.append((b, m, k, 18 * b, widths, 84 * widths, 42 * 18, 63, *mean))
    return text(result)


def check(rows):
    for row in rows:
        if row.index == 0:
            verify_scale.check(row)
        yield row


def repeat(env, roots, locked):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "scale"
        sd.build(exe)
        for name, root in roots.items():
            out = Path(tmp) / f"{name}.bin"
            collect_scale.run(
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
    fixed, eligibility, dev, lock = sd.tune(
        check(sd.read(folder, "development", roots["development"]))
    )
    require(lock == (folder / "selected.tsv").read_text(), "changed choices")
    result.update(
        {
            "development.tsv": dev,
            "selected.tsv": lock,
            "panels.tsv": panels(env),
            "costs.tsv": costs(env, fixed),
        }
    )
    groups = defaultdict(se.Sample)
    validation = defaultdict(se.Sample)
    for panel in ("validation", *BLIND):
        target = groups if panel in BLIND else validation
        for row in check(sd.read(folder, panel, roots[panel], fixed)):
            target[row.family, row.budget].add(row)
        print(
            f"Checked through {panel} in {time.perf_counter() - start:.2f} seconds.",
            flush=True,
        )
    result["validation.tsv"] = se.validation(validation)
    result.update(se.summarize(groups, eligibility))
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
