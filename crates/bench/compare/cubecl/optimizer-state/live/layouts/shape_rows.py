"""Rebuild and independently check the A16 process pairs for the three 232 trials."""

import csv
import hashlib
import json
import math
import random
import re
from pathlib import Path
from statistics import median

import controls
from controls import OPS, require

DEFAULT = (
    Path(__file__).resolve().parents[7]
    / "docs/performance/burn/profiling/a16-live-groups/layouts/shapes"
)
# Seed, batch, hidden, steps, group width, target interval.
TRIALS = {
    "irregular-232": (3283, 65, 127, 24, 6, 5),
    "single-232": (5563, 1, 47, 17, 17, 3),
    "tiny-232": (41, 17, 31, 35, 7, 8),
}
TASKS = {"lake": [11, 4], "inventory": [13, 5], "cliff": [37, 4]}
SIDES = {"rust": "rust", "jax": "peer"}
CALLS = {"train": 51, "infer": 401}
ORDER = 227232
N = 12


def first(i):
    swaps = random.Random(ORDER).sample(range(1, N // 2), N // 4)
    return "jax" if bool(i % 2) != (i // 2 in swaps) else "rust"


def quantiles(values):
    times = sorted(values)
    return {"median": median(times), "p95": times[math.ceil(0.95 * len(times)) - 1]}


def numeric(case, op):
    result = case[op]
    require(result["policy_disagreement_pairs"] == [], "action disagreement")
    for start in case["starts"]:
        require(
            start["policy_difference"][op]
            == {"mean_delta": 0.0, "residual": 0.0, "states": []},
            "changed action",
        )

    def delta(field):
        a, b = (result[side][field] for side in SIDES)
        if field == "values":
            a, b = ([x for row in rows for x in row] for rows in (a, b))
        return max(abs(x - y) for x, y in zip(a, b, strict=True))

    out = {"retained_q": delta("values")}
    if op == "train":
        out.update(
            retained_loss=delta("losses"),
            **case["weight_gap"],
            first_loss=result["gap"]["first_loss"],
            last_loss=result["gap"]["last_loss"],
        )
    for side in SIDES:
        out[side + "_repeat_loss"] = result[side]["max_loss_repeat_delta"]
        for field in ("mean", "start", "q_rmse"):
            out[side + "_" + field] = result[side]["quality"][field]
    return out


def observations(case, key):
    rows = []
    for i, start in enumerate(case["starts"]):
        require(
            start["first"] == first(i) and start["cuda_libs"] == case["cuda_libs"],
            "order or CUDA library change",
        )
        for side in SIDES:
            rows.append(
                dict(
                    **key,
                    pair=i,
                    first=start["first"],
                    side=side,
                    setup_ns=start["setup_ns"][side],
                    **start["memory"][side],
                )
            )
    evidence = dict(
        **key, workload=case["workload_sha256"], replay=case["replay_sha256"]
    )
    for op in OPS:
        evidence.update({f"{op}_{k}": v for k, v in numeric(case, op).items()})
        for side in SIDES:
            data = case[op][side]
            blocks = data["blocks_ns"]

            def pool(exclude=None, blocks=blocks):
                return quantiles(
                    t for j, b in enumerate(blocks) if j != exclude for t in b
                )

            evidence.update({f"{op}_{side}_{name}_ns": t for name, t in pool().items()})
            for i, block in enumerate(blocks):
                record = case["starts"][i]
                row = rows[2 * i + int(side == "jax")]
                warm = data["warmup_ns"][i]
                require(
                    len(warm) == 5
                    and all(v > 0 for v in warm)
                    and warm[0] == record["first_ns"][op][side],
                    "warmup",
                )
                (condition,) = case[op]["diagnostics"][i]["conditions"][side]
                require(condition["operation"] == "train", "incorrect preconditioner")
                timing = dict(
                    first=warm[0],
                    warm=sum(warm),
                    extra=condition["ns"],
                    total=sum(block),
                    **quantiles(block),
                )
                timing.update({"omit_" + k: v for k, v in pool(i).items()})
                row.update({f"{op}_{k}_ns": v for k, v in timing.items()})
                row.update(
                    {
                        f"{op}_calls": condition["calls"],
                        f"{op}_wait": case[op]["scheduler"][side]["share"][i],
                    }
                )
                for point in ("before", "after"):
                    row[f"{op}_{point}"] = condition["sm_mhz_" + point]
    for side in SIDES:
        evidence[side + "_ready_ns"] = case["ready_ns"][side]
    return rows, evidence


def info(folder):
    binaries = {}
    for line in (folder / "prefix.sha256").read_text().splitlines():
        sha, name = line.split()
        key = Path(name).name
        require(
            re.fullmatch(r"prefix|control(?:_[a-z_]+)?\.py", key)
            and key not in binaries
            and re.fullmatch("[0-9a-f]{64}", sha),
            "invalid manifest",
        )
        binaries[key] = sha
    versions = dict(
        line.split() for line in (folder / "versions.txt").read_text().splitlines()
    )
    require(
        all(
            re.fullmatch(r"[a-z0-9-]+", k) and re.fullmatch(r"[.0-9a-z]+", v)
            for k, v in versions.items()
        ),
        "version metadata",
    )
    return {"sha256": binaries, "packages": versions, "reports": {}}


def extract(folder):
    """Read the original reports and metadata without copying host paths or logs."""
    raw = folder / "shapes"
    meta = info(folder)
    files = controls.rebuild(raw, set(TRIALS), "a16-232")
    files = {
        k: [dict(candidate="prefix", reference="jax", **r) for r in rows]
        for k, rows in files.items()
    }
    files.update(processes=[], checks=[])
    for name, shape in TRIALS.items():
        blob = (raw / (name + ".json")).read_bytes()
        meta["reports"][name] = hashlib.sha256(blob).hexdigest()
        report = json.loads(blob)
        header = {k: v for k, v in report.items() if k not in ("results", "policy")}
        require(header == meta.setdefault("header", header), "mixed run settings")
        seed, batch, hidden, steps, width, sync = shape
        for case in report["results"].values():
            spec = case["spec"]
            task = spec["task"]
            require(
                spec
                == {
                    "task": task,
                    "method": "double",
                    "batch": batch,
                    "hidden": hidden,
                    "steps": steps,
                    "seed": seed,
                    "sync": sync,
                    "group_steps": width,
                    "gamma": 0.95,
                    "rate": 0.004,
                    "engine": "rolling",
                    "inference": "graph",
                    "defer_losses": True,
                    "boundary": "fit",
                },
                "wrong shape",
            )
            require(
                case["host_head"] == TASKS[task]
                and case["jax"] == meta["packages"]["jax"],
                "head or version",
            )
            for field in ("cuda_libs", "build"):
                require(case[field] == meta.setdefault(field, case[field]), field)
            starts, numeric_row = observations(case, {"trial": name, "task": task})
            files["processes"].extend(starts)
            files["checks"].append(numeric_row)
    return meta, {
        name: [{k: str(v) for k, v in r.items()} for r in rows]
        for name, rows in files.items()
    }


def load(folder):
    files = controls.read(folder)
    for name in ("processes", "checks"):
        with (folder / f"{name}.csv").open(newline="") as f:
            files[name] = list(csv.DictReader(f, strict=True))
    return json.loads((folder / "manifest.json").read_text()), files
