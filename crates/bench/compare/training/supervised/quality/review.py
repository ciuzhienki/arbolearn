"""Reduce a complete supervised quality panel and verify the retained evidence."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "archive"))
from _audit import SIDES, mismatch, require, validate
from archive import hashes, line, sha

SEEDS = (41, *range(401, 413))
SHAPES = {"odd": [17, 12, 31, 3], "wide": [128, 32, 128, 8]}
CASES = (
    "ce-odd",
    "soft-odd",
    "mse-odd",
    "ce-wide",
    "ce-wide-powi",
    "mse-wide",
    "mse-wide-powi",
)
POINTS = ("0", "1", "33", "129")


def reduce_report(report, status, case, seed):
    validate(report, status)
    obj, size, *audit = case.split("-")
    t = report["trials"][0]
    require(
        report["spec"]
        == {
            "objective": obj,
            "seed": seed,
            "shape": SHAPES[size],
            "rate": 0.004,
            "group": True,
        }
        and report["pairs"] == 1
        and report["powi"] is bool(audit)
        and (audit or len(t["times_ns"]["rust"]) == 1)
        and t["backend"] == "cpu"
        and t["build"]["cpu_fast"],
        "wrong workload or repeat count",
    )
    execution = report["execution"].copy()
    (cpu,) = execution.pop("affinity")
    common = {
        "execution": execution,
        "build": t["build"],
        "jax": {
            k: v
            for k, v in t["jax"].items()
            if k not in ("setup_ns", "fixture", "powi")
        },
        "atol": report["atol"],
        "rtol": report["rtol"],
    }
    checks = t["checks"]
    row = {
        "case": case,
        "seed": seed,
        "cpu": cpu,
        "fixture": t["fixture"],
        "exit": status,
        "through_33": report["matched"],
        "at_129": report["trajectory_match"],
        "gap": {n: checks[n]["gap"] for n in POINTS},
        "quality": {
            n: {s: checks[n][s]["quality"] for s in SIDES} for n in ("0", "129")
        },
        "disagreements": checks["129"].get("disagreements"),
        "worker_sha256": {s: sha(line([checks[n][s] for n in POINTS])) for s in SIDES},
    }
    # The first-batch guard applies at each nonempty prefix independently.
    for n, c in checks.items():
        if not c["first_loss_ok"]:
            row.setdefault("initial_failures", {})[n] = {
                s: c[s]["first_loss_mismatch"]
                for s in SIDES
                if "first_loss_mismatch" in c[s]
            }
    return common, row


def collect(roots):
    inputs = {}
    metadata = {}
    for root in roots:
        for p in root.glob("*-group*.json"):
            require(p.stem not in inputs, "duplicate workload")
            inputs[p.stem] = p
        for k, v in hashes(root).items():
            require(metadata.setdefault(k, v) == v, "conflicting digests")
    common, rows = None, []
    for case in CASES:
        for seed in SEEDS:
            key = f"{seed}-{case.removesuffix('-powi')}-group" + (
                "-audit" if case.endswith("-powi") else ""
            )
            require(key in inputs, f"missing {key}")
            p = inputs.pop(key)
            config, row = reduce_report(
                json.loads(p.read_bytes()),
                int(p.with_suffix(".exit").read_bytes()),
                case,
                seed,
            )
            if common is None:
                common = config
            require(config == common, f"{key} used different workers")
            rows.append(row)
    require(not inputs, "unexpected group reports")
    return line({"hashes": metadata, **common}) + b"".join(map(line, rows))


def verify(payload):
    header, *rows = map(json.loads, payload.splitlines())
    require((header["atol"], header["rtol"]) == (5e-6, 5e-5), "wrong tolerance")
    plan = header["execution"].get("cpu_plan", False)
    require(
        header["build"].get("cpu_plan", False) is plan
        and (not plan or header["build"]["mlp_plan"]),
        "inconsistent CPU plan",
    )
    source = header["hashes"]
    require(
        header["execution"]["program_sha256"] in source.values()
        and header["execution"]["supervised_jax_sha256"] == source["jax_peer.py"],
        "wrong worker digests",
    )
    require(
        [(r["case"], r["seed"]) for r in rows]
        == [(k, s) for k in CASES for s in SEEDS],
        "incomplete panel",
    )
    groups = {case: [] for case in CASES}
    for r in rows:
        case = r["case"]
        groups[case].append(r)
        _, d, h, c = SHAPES[case.split("-")[1]]
        failed = set(r.get("initial_failures", {}))
        for n in POINTS:
            for field, size in (
                ("losses", int(n)),
                ("scores", 512 * c),
                ("params", (d + 1) * h + (h + 1) * c),
            ):
                bad = mismatch(r["gap"][n][field], size)
                if bad:
                    failed.add(n)
                    if field == "losses":
                        require(
                            bad["step"] == bad["index"] + 1 and bad["repeat"] == 0,
                            "wrong loss position",
                        )
        short = not failed.intersection(("0", "1", "33"))
        require(
            r["through_33"] is short
            and r["at_129"] is ("129" not in failed)
            and r["exit"] == int(not short),
            "wrong verdict",
        )
        for n in ("0", "129"):
            for s in SIDES:
                q = r["quality"][n][s]
                if case.startswith("mse"):
                    require(0 <= q["mae"] <= q["rmse"] < math.inf, "bad regression")
                else:
                    require(
                        0 <= q["ce"] < math.inf and q["accuracy"] * 512 in range(513),
                        "bad classification",
                    )
        if case.startswith("mse"):
            require(r["disagreements"] is None, "unexpected class labels")
        else:
            x, y = [r["quality"]["129"][s]["accuracy"] for s in SIDES]
            require(
                abs(x - y) * 512 <= r["disagreements"] <= 512,
                "invalid label differences",
            )
        if case.endswith("-powi"):
            native = groups[case.removesuffix("-powi")][len(groups[case]) - 1]
            require(
                r["fixture"] == native["fixture"]
                and r["worker_sha256"]["rust"] == native["worker_sha256"]["rust"]
                and all(
                    r["quality"][n]["rust"] == native["quality"][n]["rust"]
                    for n in ("0", "129")
                ),
                "changed fixture or Burn trajectory",
            )
    return groups


def failures(rows, field):
    return ", ".join(str(r["seed"]) for r in rows if not r[field]) or "-"


def tables(groups):
    yield "| Case | Through 33 | At 129 | Both | Early Failures | Failed at 129 | Label Differences |"
    yield "| --- | ---: | ---: | ---: | --- | --- | ---: |"
    for case, rows in groups.items():
        short = sum(r["through_33"] for r in rows)
        long = sum(r["at_129"] for r in rows)
        both = sum(r["through_33"] and r["at_129"] for r in rows)
        labels = (
            "-" if case.startswith("mse") else sum(r["disagreements"] for r in rows)
        )
        yield f"| {case} | {short} | {long} | {both} | {failures(rows, 'through_33')} | {failures(rows, 'at_129')} | {labels} |"
    yield ""
    yield "### Held-Out Quality After 129 Updates"
    yield ""
    yield "| Case | Metric | Initial Burn | Burn | JAX | Mean Difference | Paired SE | Largest Absolute Difference |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for case, rows in groups.items():
        metrics = ("rmse", "mae") if case.startswith("mse") else ("ce", "accuracy")
        for metric in metrics:
            burn, jax = [[r["quality"]["129"][s][metric] for r in rows] for s in SIDES]
            initial = statistics.mean(r["quality"]["0"]["rust"][metric] for r in rows)
            delta = [x - y for x, y in zip(burn, jax, strict=True)]
            se = statistics.stdev(delta) / math.sqrt(len(delta))
            label = metric.upper() if metric != "accuracy" else "Accuracy"
            yield (
                f"| {case} | {label} | {initial:.7f} | {statistics.mean(burn):.7f} | {statistics.mean(jax):.7f} | "
                f"{statistics.mean(delta):+.4g} | {se:.4g} | {max(map(abs, delta)):.4g} |"
            )


def plan_table(ordinary, plan):
    """Check the published comparison before summarizing changes in loss gaps."""
    pairs = [p for case in CASES for p in zip(ordinary[case], plan[case], strict=True)]
    fields = ("fixture", "quality", "disagreements", "exit", "through_33", "at_129")
    for a, b in pairs:
        require(
            all(a[k] == b[k] for k in fields)
            and a["worker_sha256"]["jax"] == b["worker_sha256"]["jax"]
            and a["worker_sha256"]["rust"] != b["worker_sha256"]["rust"],
            f"changed comparison for {a['case']} seed {a['seed']}",
        )
    yield "| Updates | Changed Summaries | Changed Peaks | Largest Peak Change | Loss Failures | Changed First Values |"
    yield "| ---: | ---: | ---: | ---: | ---: | ---: |"
    for n in POINTS:
        gaps = [(a["gap"][n], b["gap"][n]) for a, b in pairs]
        require(
            all(a[k] == b[k] for a, b in gaps for k in ("scores", "params")),
            "different score or parameter summaries",
        )
        losses = [(a["losses"], b["losses"]) for a, b in gaps]
        peaks = [abs(a["max_abs"] - b["max_abs"]) for a, b in losses]
        first = [(a["first"], b["first"]) for a, b in losses]
        for a, b in first:
            require(
                (a and a["step"]) == (b and b["step"])
                and (not a or a["reference"] == b["reference"]),
                "different first loss failure",
            )
        yield (
            f"| {n} | {sum(a != b for a, b in losses)} | {sum(x > 0 for x in peaks)} | "
            f"{max(peaks):.6g} | {sum(a is not None for a, _ in first)} | "
            f"{sum(a != b for a, b in first)} |"
        )


def trace_comparison(ordinary, plan):
    """Compare the two Rust loss traces directly after validating both report sets."""

    def reports(roots):
        return {
            p.name: json.loads(p.read_bytes())["trials"][0]["checks"]
            for root in roots
            for p in root.glob("*-group*.json")
        }

    old, new = reports(ordinary), reports(plan)
    gaps = []
    for name, before in old.items():
        after = new[name]
        for n in POINTS:
            require(
                before[n]["rust"]["quality"] == after[n]["rust"]["quality"],
                f"different Rust quality at {n} for {name}",
            )
        x, y = [c["129"]["rust"]["losses"] for c in (before, after)]
        gaps.append([abs(a - b) for a, b in zip(x, y, strict=True)])
    changed = sum(x > 0 for row in gaps for x in row)
    return (
        f"Training losses differed in {sum(any(row) for row in gaps)} pairs at "
        f"{changed:,} of {sum(map(len, gaps)):,} updates. "
        f"The largest absolute difference was {max(map(max, gaps)):.6g}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=HERE / "seeds.jsonl")
    parser.add_argument(
        "--raw", type=Path, nargs="+", help="verify these source directories"
    )
    parser.add_argument(
        "--baseline-raw", type=Path, nargs="+", help="compare ordinary losses with --raw"
    )
    parser.add_argument(
        "--create", action="store_true", help="write a new archive from --raw"
    )
    parser.add_argument(
        "--readme", action="store_true", help="check the corresponding published tables"
    )
    args = parser.parse_args()
    raw = collect(args.raw) if args.raw else None
    if args.create:
        require(raw is not None, "--create requires --raw")
        payload = raw
    else:
        payload = args.archive.read_bytes()
        if raw is not None:
            require(raw == payload, "different source evidence")
    groups = verify(payload)
    execution = json.loads(payload.splitlines()[0])["execution"]
    plan = execution.get("cpu_plan", False)
    text = "\n".join(tables(groups))
    traces = ""
    if args.baseline_raw:
        require(plan and args.raw, "--baseline-raw needs a CPU plan and --raw")
        ordinary = collect(args.baseline_raw)
        require(ordinary == (HERE / "seeds.jsonl").read_bytes(), "different baseline")
        traces = trace_comparison(args.baseline_raw, args.raw)
    if args.readme:
        readme = (HERE / ("plan/README.md" if plan else "README.md")).read_text()
        if plan:
            ordinary = (HERE / "seeds.jsonl").read_bytes()
            require(
                sha(ordinary) in readme
                and execution["program_sha256"] in readme
                and (not traces or traces in readme),
                "stale comparison",
            )
            text = "\n".join(plan_table(verify(ordinary), groups))
        require(text in readme and sha(payload) in readme, "stale tables or digest")
    if args.create:
        with args.archive.open("xb") as file:
            file.write(payload)
    print(text)
    if traces:
        print(traces)


if __name__ == "__main__":
    main()
