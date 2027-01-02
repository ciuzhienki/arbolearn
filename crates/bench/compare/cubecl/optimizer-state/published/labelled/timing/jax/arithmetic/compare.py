"""Audit two within-library interventions against the registered trajectories."""

import gzip
import json
import re
import sys
from pathlib import Path
from statistics import fmean, stdev

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import agreement as gate
from agreement import DIGEST, FIELDS, STEPS, line, require, review, sha, table

EXTRA = ("ordinary", "powi")
CONTRASTS = {
    "Burn": ("window", "ordinary"),
    "JAX": ("powi", "jax"),
    "Shared": ("window", "powi"),
}


def original():
    data = gzip.decompress((HERE.parent / review.ARCHIVE).read_bytes())
    gate.restore(data, (HERE.parent / "versions.txt").read_bytes())
    return sha(data), list(map(json.loads, data.splitlines()[1:]))


def protocol():
    digest = sha((HERE / "protocol.md").read_bytes())
    require(
        (HERE / "protocol.sha256").read_text().split() == [digest, "protocol.md"],
        "changed protocol",
    )
    return digest


def compact(primary, controls, pair):
    order = pair["trial"]
    identity, spec, arrays = gate.training_set(primary, order)
    require(identity == pair["fixture"], "mismatched input")
    losses, checks = {}, {}
    for path, modes in ((primary, gate.MODES), (controls, EXTRA)):
        runs, values, snapshots = review.read_pair(path, order, modes)
        losses.update(zip(modes, values, strict=True))
        checks.update(zip(modes, snapshots, strict=True))
        if path == primary:
            require(
                all(runs[k]["sha256"] == pair[k]["sha256"] for k in modes),
                "wrong reference worker",
            )
    control = runs["powi"]
    require(
        control["fixture"] == identity
        and control["jax"] == "0.12.2"
        and control["precision"] == "highest"
        and control["backend"] == "gpu",
        "wrong JAX control",
    )
    result = {"order": order, "digests": [runs[k]["sha256"] for k in EXTRA]}
    for label, modes in CONTRASTS.items():
        result[label] = gate.metrics(
            order["case"],
            spec,
            arrays,
            [losses[m] for m in modes],
            [checks[m] for m in modes],
            modes,
        )
    return result


def source(root):
    primary, controls = root / "primary", root / "controls"
    digest, pairs = original()
    require(
        (controls / "protocol.sha256").read_text().split()
        == [protocol(), "protocol.md"],
        "different protocol",
    )
    names = {
        f"{p['trial']['case']}-{p['trial']['seed']}-{m}" for p in pairs for m in EXTRA
    }
    require(
        {q.stem for q in controls.glob("*.json")} == names,
        "incomplete or extra controls",
    )
    workers = {k: (controls / k).read_text().strip() for k in ("worker", "peer")}
    meta = {"reference": digest, "protocol": protocol(), **workers}
    return line(meta) + b"".join(line(compact(primary, controls, p)) for p in pairs), (
        primary / "versions.txt"
    ).read_bytes()


def bind(p, q):
    # Each snapshot must refer to exactly the same bytes and score in every
    # comparison in which it appears. Keep later failures cumulative.
    require(
        p["trial"] == q["order"]
        and len(q["digests"]) == 2
        and all(re.fullmatch(DIGEST, x) for x in q["digests"]),
        "wrong trial",
    )
    case = p["trial"]["case"]
    gate.annotate(case, p["checks"])
    samples = {}
    for name, modes in [("Original", gate.MODES), *CONTRASTS.items()]:
        if name == "Original":
            checks = p["checks"]
        else:
            checks = q[name]
            gate.annotate(case, checks)
        for i, m in enumerate(modes):
            for row in checks:
                key = row["step"], m
                evidence = row["quality"][i], *(row[k]["digests"][i] for k in FIELDS)
                require(
                    samples.setdefault(key, evidence) == evidence,
                    "state changed across comparisons",
                )
    q["Original"] = p["checks"]


def restore(data, versions):
    digest, pairs = original()
    meta, *rows = map(json.loads, data.splitlines())
    require(
        versions == (HERE.parent / "versions.txt").read_bytes()
        and meta["reference"] == digest
        and meta["protocol"] == protocol()
        and all(re.fullmatch(DIGEST, meta[k]) for k in ("worker", "peer"))
        and not re.search(rb"[/@\\]", data),
        "different workers or settings",
    )
    for p, q in zip(pairs, rows, strict=True):
        bind(p, q)
    return rows


def summaries(rows):
    def passed(group, label):
        return {
            i
            for i, row in enumerate(group)
            if len(row[label][-1]["passed"]) == len(FIELDS)
        }

    for case in gate.CASES:
        group = [q for q in rows if q["order"]["case"] == case]
        old = passed(group, "Original")
        for label in ("Original", *CONTRASTS):
            kept = passed(group, label)
            counts = [
                sum(len(row[label][i]["passed"]) == len(FIELDS) for row in group)
                for i in range(len(STEPS))
            ]
            changes = [a - b for row in group for a, b in [row[label][-1]["quality"]]]
            maximum = max(
                step["weights"]["max_abs"] for row in group for step in row[label]
            )
            moved = (
                f"{len(kept - old)} / {len(old - kept)}" if label == "Shared" else "-"
            )
            bitwise = sum(
                all(
                    step[k]["digests"][0] == step[k]["digests"][1]
                    for step in row[label]
                    for k in FIELDS
                )
                for row in group
            )
            yield [
                case,
                label,
                *counts,
                bitwise,
                moved,
                f"{maximum:.4g}",
                f"{fmean(changes):+.6f} ± {stdev(changes) / len(changes) ** 0.5:.6f}",
            ]


def report(data, versions):
    yield from table(
        "Case,Comparison,33,129,1089,1090,Exact,Gain / Loss,Max Weight Gap,Quality Change ± SE",
        summaries(restore(data, versions)),
    )


if __name__ == "__main__":
    review.archive(
        review.arguments(__doc__), gate.STUDY._replace(directory=HERE), source, report
    )
