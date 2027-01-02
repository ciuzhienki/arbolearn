"""Verify paired A16 comparisons between supervised Rust workers."""

import argparse
import hashlib
import json
import lzma
import random
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "archive"))

from _audit import finite, numerical, require
from _regression.paired import compare_blocks, summarize, valid_block
from control_config import pair_order

SIDES = ("rust", "reference")
CASES = {
    "ce-odd": [17, 12, 31, 3],
    "mse-wide": [128, 32, 128, 8],
    "soft-tiny": [1, 12, 7, 3],
}
CONTROLS = {
    "width": ("ml3", "ml3", 32, 8),
    "provider": ("ml5", "ml4", 8, 8),
    "reduction": ("ml6", "ml5", 8, 8),
}
BINDING = {
    "binding": ("ml9", "ml8", 32, 32),
    "ml9 width": ("ml9", "ml9", 32, 8),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def schedule(start=461):
    cases = list(CASES)
    shuffle = random.Random(start)
    for seed, reverse in enumerate(pair_order(12, start), start):
        shuffle.shuffle(cases)
        for case in cases:
            yield case, seed, list(SIDES[::-1] if reverse else SIDES)


def check_trial(t, repeat=31, *, clock_mhz=1755, keep_failures=False):
    checks = {}
    for step, row in t["checks"].items():
        require("jax" not in row, "unexpected peer")
        # The shared numerical checker names its reference slot after the JAX worker.
        checks[step] = row | {"jax": row["reference"]}
        if not keep_failures or row["close"]:
            require(row.get("disagreements", 0) == 0, "classification disagreement")
            for key in SIDES:
                require(row[key]["repeat"]["max_abs"] == 0, "unstable loss repeats")
    numerical(t | {"checks": checks}, t["spec"], repeat)
    for key in SIDES:
        require(valid_block(t["times_ns"][key], repeat), "invalid timing block")
        for n in (1, 33):
            require(
                checks[str(n)][key]["losses"] == checks["129"][key]["losses"][:n],
                "different loss prefix",
            )
        for field in ("first_call_ns", "setup_ns"):
            value = t[field][key]
            require(type(value) is int and value > 0, "invalid setup or first request")
        clocks = t["sm_mhz"][key]
        require(
            isinstance(clocks, list)
            and len(clocks) == 2
            and all(x is None or (type(x) is int and x > 0) for x in clocks)
            and (clock_mhz is None or clocks == [clock_mhz, clock_mhz]),
            "invalid clock",
        )
        for metric in ("peak_mib", "gpu_resident_mib"):
            n = t["memory"][key][metric]
            require(finite(n) and n > 0, "invalid memory reading")


def eligible(trials):
    return all(t["matched"] and t["trajectory_match"] for t in trials)


def check_trials(trials, status, fixtures, *, start=461, **options):
    for t, (case, seed, order) in zip(trials, schedule(start), strict=True):
        spec = {
            "objective": case.split("-")[0],
            "group": True,
            "shape": CASES[case],
            "seed": seed,
            "rate": 0.004,
        }
        require(
            t["case"] == case and t["spec"] == spec and t["order"] == order,
            "wrong case, seed or process order",
        )
        require(
            re.fullmatch("[0-9a-f]{64}", t["fixture"])
            and fixtures.setdefault((case, seed), t["fixture"]) == t["fixture"],
            "fixture changed",
        )
        check_trial(t, **options)
    require(len(set(fixtures.values())) == 36, "duplicate fixture")
    require(
        type(status) is int and status == int(not eligible(trials)),
        "unexpected exit code",
    )


def timing(trials):
    if not eligible(trials):
        return ["withheld", "-", "-", "-", "-", "-"]
    times = [[t["times_ns"][key] for t in trials] for key in SIDES]
    pooled = [summarize(v, 32 * trials[0]["spec"]["shape"][0]) for v in times]
    paired = compare_blocks(*times)
    fields = [
        " / ".join(f"{r[k] / 1000:.3f}" for r in pooled)
        for k in ("median_us", "p95_us")
    ]
    fields.append(" / ".join(f"{r['per_second']:,.0f}" for r in pooled))
    pairs = [paired[k] for k in ("median", "p95")]
    fields.append(" / ".join(f"{m['median_ratio']:.3f}" for m in pairs))
    fields.append(" / ".join(str(sum(v < 1 for v in m["ratios"])) for m in pairs))
    fields.append(
        " / ".join(
            f"{statistics.median(t['first_call_ns'][key] for t in trials) / 1e6:.1f}"
            for key in SIDES
        )
    )
    return fields


def counters(trials):
    fields = []
    for metric in ("peak_mib", "gpu_resident_mib"):
        values = []
        for key in SIDES:
            data = [t["memory"][key][metric] for t in trials]
            values.append(f"{max(data):.2f}")
        fields.append(" / ".join(values))
    fields.append(
        " / ".join(
            str(sum(t[k] for t in trials)) for k in ("matched", "trajectory_match")
        )
    )
    for field in ("losses", "params", "scores"):
        peak = max(
            row["gap"][field]["max_abs"] for t in trials for row in t["checks"].values()
        )
        fields.append(f"{peak:.5g}")
    return fields


def check(reports, exits, controls=CONTROLS):
    fixtures, binaries, builds = {}, {}, {}
    for name, (left, right, width, ref_width) in controls.items():
        panel = reports[name]
        cfg = panel["execution"]
        require(
            cfg["accelerator"] == ["NVIDIA A16, 580.178.04"]
            and cfg["workers"] == 2
            and cfg["affinity"] == [0, 1]
            and panel["rolling"] == {"rust": width, "reference": ref_width},
            "different accelerator, affinity or width",
        )
        workers = (left, right)
        for key, worker, digest in zip(
            SIDES,
            workers,
            (cfg["program_sha256"], cfg["reference_sha256"]),
            strict=True,
        ):
            require(
                re.fullmatch("[0-9a-f]{64}", digest)
                and binaries.setdefault(worker, digest) == digest
                and cfg["cubecl_environments"][key] == "q-control-" + digest[:16],
                "different executable or tuning environment",
            )
        check_trials(panel["trials"], exits[name], fixtures)
        for t in panel["trials"]:
            for key, worker in zip(SIDES, workers, strict=True):
                build = t["build"][key]
                require(builds.setdefault(worker, build) == build, "inconsistent build")
    require(len(set(binaries.values())) == len(binaries), "duplicate binary")
    baseline = builds["ml8" if controls == BINDING else "ml4"]
    check_build(baseline)
    if controls == BINDING:
        require(builds["ml9"] == baseline, "different binding flags")
        return binaries
    require(
        builds["ml3"] == baseline
        and builds["ml5"]
        == builds["ml6"]
        == baseline | {"cube_lt": True, "joint_rows": True},
        "different build flags",
    )
    for triple in zip(*(reports[name]["trials"] for name in CONTROLS), strict=True):
        for step in ("0", "1", "33", "129"):
            w, p, r = [t["checks"][step] for t in triple]
            require(
                w["reference"] == w["rust"] == p["reference"]
                and p["rust"] == r["reference"],
                "inconsistent reference outcomes",
            )
    return binaries


def check_build(baseline):
    require(
        baseline["debug_assertions"] is False
        and baseline["cube_lt"] is False
        and all(
            baseline[k] is True
            for k in (
                "cube_blas",
                "profile_rolling",
                "cube_adam",
                "row_losses",
                "checked_gradients",
                "eager_cuda",
            )
        ),
        "wrong build",
    )


def table(header, rows):
    yield "| " + " | ".join(header.split(",")) + " |"
    yield "| --- | --- |" + " ---: |" * (header.count(",") - 1)
    for row in rows:
        yield "| " + " | ".join(map(str, row)) + " |"


def quality(groups):
    for case in CASES:
        metrics = ("rmse", "mae") if case == "mse-wide" else ("ce", "accuracy")
        for metric in metrics:
            cells = [case, metric.upper() if metric != "accuracy" else "Accuracy"]
            for step in ("33", "129"):
                values = [
                    t["checks"][step]["reference"]["quality"][metric]
                    for t in groups["width", case]
                ]
                cells.append(f"{statistics.mean(values):.6f}")
            for control in ("provider", "reduction"):
                rows = [t["checks"]["129"] for t in groups[control, case]]
                changes = [
                    row["rust"]["quality"][metric] - row["reference"]["quality"][metric]
                    for row in rows
                ]
                cells.append(
                    f"{statistics.mean(changes):.4g} / {max(map(abs, changes)):.4g}"
                )
            yield cells


def failures(reports):
    for name, report in reports.items():
        for t in report["trials"]:
            if eligible([t]):
                continue
            require(
                t["matched"] and t["case"] == "mse-wide",
                "unexpected short or classification failure",
            )
            row = t["checks"]["129"]
            require(row["gap"]["losses"]["first"] is None, "unexpected loss mismatch")
            cells = [name, t["spec"]["seed"]]
            for field in ("params", "scores"):
                first = row["gap"][field]["first"]
                cells.append(
                    f"{first['index']} / {first['abs_difference']:.5g} / {first['tolerance']:.5g}"
                )
            for metric in ("rmse", "mae"):
                delta = (
                    row["rust"]["quality"][metric] - row["reference"]["quality"][metric]
                )
                cells.append(f"{delta:+.5g}")
            yield cells


def costs(trials):
    if not eligible(trials):
        return ["withheld", "-", "-", "-", "-"]
    warm, first, rss = [], [], []
    a, b = SIDES
    for t in trials:
        times = t["times_ns"]
        warm.append((statistics.median(times[a]) - statistics.median(times[b])) / 1e6)
        first.append((t["first_call_ns"][a] - t["first_call_ns"][b]) / 1e6)
        rss.append(t["memory"][a]["peak_mib"] - t["memory"][b]["peak_mib"])

    def spread(values):
        return " / ".join(f"{f(values):+.2f}" for f in (min, statistics.median, max))

    setup = [statistics.median(t["setup_ns"][k] for t in trials) / 1e6 for k in SIDES]
    return [
        f"{statistics.median(warm):+.3f}",
        " / ".join(f"{x:.1f}" for x in setup),
        spread(first),
        sum(v < 0 for v in first),
        spread(rss),
    ]


def check_binding(reports):
    for old, bound, new in zip(
        *(reports[k]["trials"] for k in ("width", *BINDING)), strict=True
    ):
        for t in (bound, new):
            require(
                all(
                    t[k] == old[k]
                    for k in ("fixture", "checks", "build", "reference_loss")
                ),
                "different inputs, build flags or numerical outcomes",
            )
        for t, expected in ((bound, 0), (new, 4)):
            memory = t["memory"]
            require(
                memory["rust"]["gpu_resident_mib"]
                - memory["reference"]["gpu_resident_mib"]
                == expected,
                "unexpected device sample change",
            )


def group_cases(reports):
    return {
        (name, case): [t for t in reports[name]["trials"] if t["case"] == case]
        for name in reports
        for case in CASES
    }


def comparisons(groups, cost_controls):
    yield from table(
        "Control,Case,P50,P95,Rows per Second,Paired Ratios,Lower Counts,First Request",
        ((*key, *timing(ts)) for key, ts in groups.items()),
    )
    yield ""
    yield from table(
        "Control,Case,Peak RSS,Device Sample,Checks,Loss Gap,Parameter Gap,Score Gap",
        ((*key, *counters(ts)) for key, ts in groups.items()),
    )
    yield ""
    yield from table(
        "Control,Case,P50 Change,Setup,First Request Change,Lower Count,Peak RSS Change",
        ((*key, *costs(ts)) for key, ts in groups.items() if key[0] in cost_controls),
    )


def tables(reports):
    groups = group_cases(reports)
    yield from comparisons(groups, BINDING)
    yield ""
    yield from table(
        "Case,Metric,Reference at 33,Reference at 129,Provider Change,Reduction Change",
        quality(groups),
    )
    yield ""
    yield from table(
        "Control,Seed,First Parameter,First Score,RMSE Change,MAE Change",
        failures(reports),
    )


PATCH = HERE.parents[2] / "cubecl" / "plane-reduction.patch"
VERSIONS = HERE.parent / "archive" / "gpu" / "versions.txt"


def source(root, controls=CONTROLS):
    digests = {"versions.txt": sha((root.parent / "versions.txt").read_bytes())}
    if controls == CONTROLS:
        digests[PATCH.name] = sha(PATCH.read_bytes())
    stems = {name: f"{a}-{b}" for name, (a, b, _, _) in controls.items()}
    labels = sorted({label for spec in controls.values() for label in spec[:2]})
    return pack(root, stems, {x: f"{x}-worker.sha256" for x in labels}, digests)


def pack(root, stems, manifests, digests):
    """Keep the original JSON lines and retain file names without local paths."""
    reports, exits, workers = {}, {}, {}
    for name, filename in stems.items():
        stem = root / filename
        reports[name] = stem.with_suffix(".json").read_bytes()
        status = stem.with_suffix(".exit").read_bytes()
        require(status in (b"0\n", b"1\n"), "invalid process status")
        exits[name] = int(status)
        digests[name] = sha(reports[name])
    for label, filename in manifests.items():
        path = root / filename
        raw = path.read_bytes()
        digests[path.name] = sha(raw)
        files = {}
        for line in raw.decode().splitlines():
            digest, filename = line.split()
            key = Path(filename).name
            require(
                key not in files and (key == label or re.fullmatch(r"\w+\.py", key)),
                "unexpected file",
            )
            require(re.fullmatch("[0-9a-f]{64}", digest), "invalid worker digest")
            files[key] = digest
        workers[label] = files
    meta = {"sha256": digests, "exits": exits, "workers": workers}
    return (json.dumps(meta, separators=(",", ":")) + "\n").encode() + b"".join(
        reports.values()
    )


def unpack(data):
    require(
        not re.search(rb"[/@\\]|(?:\d+\.){3}\d+\b", data), "unexpected path or address"
    )
    header, *lines = data.splitlines(keepends=True)
    meta = json.loads(header)
    reports = {}
    for name, line in zip(meta["exits"], lines, strict=True):
        require(sha(line) == meta["sha256"][name], "different report bytes")
        reports[name] = json.loads(line)
    return meta, reports


def restore(data, controls=CONTROLS):
    meta, reports = unpack(data)
    hashes = meta["sha256"]
    require(
        tuple(reports) == tuple(controls)
        and (controls != CONTROLS or hashes[PATCH.name] == sha(PATCH.read_bytes()))
        and hashes["versions.txt"] == sha(VERSIONS.read_bytes()),
        "patch or package list changed",
    )
    binaries = check(reports, meta["exits"], controls)
    for label, digest in binaries.items():
        require(
            meta["workers"][label][label] == digest,
            "binary hash differs from worker manifest",
        )
    return reports


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--raw",
        type=Path,
        help="compare the original width, provider and reduction files",
    )
    cli.add_argument(
        "--binding-raw", type=Path, help="compare the two original binding runs"
    )
    cli.add_argument(
        "--create",
        action="store_true",
        help="rebuild missing archives from the supplied inputs",
    )
    args = cli.parse_args()
    doc = (HERE / "README.md").read_text()
    reports, pending = {}, {}
    for name, plan, root in (
        ("variants", CONTROLS, args.raw),
        ("binding", BINDING, args.binding_raw),
    ):
        path = HERE / f"{name}.jsonl.xz"
        if args.create and not path.exists():
            if not root:
                cli.error(f"missing source directory for {name}")
            data = pending[path] = source(root, plan)
        else:
            data = lzma.decompress(path.read_bytes())
            if root:
                require(source(root, plan) == data, "different source data")
        require(sha(data) in doc, "stale digest")
        reports.update(restore(data, plan))
        print(name, sha(data))
    check_binding(reports)
    rendered = "\n".join(tables(reports))
    require(all(block in doc for block in rendered.split("\n\n")), "stale table")
    for path, data in pending.items():
        with path.open("xb") as out:
            out.write(lzma.compress(data, preset=3))
    print(rendered)


if __name__ == "__main__":
    main()
