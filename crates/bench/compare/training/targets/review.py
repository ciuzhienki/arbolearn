"""Read a complete paired experiment. Check correctness before comparing cost."""
# usage: python3 -B review.py DIRECTORY PHASE [--seed FILE]

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from statistics import geometric_mean, median

import numpy as np
from collect import ARMS, args_for, require, sha
from graphics import BLOCK
from graphics_review import repeat


def digest(root):
    files = sorted(
        p
        for p in root.iterdir()
        if p.name in ("design.json", "end.txt", "device.csv")
        or p.name.endswith(".json.gz")
    )
    data = "".join(f"{sha(p)}  {p.name}\n" for p in files).encode()
    return (
        len(files),
        sum(p.stat().st_size for p in files),
        hashlib.sha256(data).hexdigest(),
    )


def identity(row):
    header = row["header"]
    require(header["backend"] == "gpu", "backend")
    keys = ("cube_lt", "cube_root", "grouped_adam", "joint_rows", "eager_cuda")
    require(all(header["build"][k] for k in keys), "wrong graph mode")
    return json.dumps(
        [header[k] for k in ("weights", "problem", "build")],
        sort_keys=True,
        allow_nan=False,
    )


def check_array(original, changed):
    x = np.asarray(original, dtype=float)
    y = np.asarray(changed, dtype=float)
    require(x.shape == y.shape and x.size, "array shape")
    require(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite")
    diff = np.abs(y - x)
    same = (x == y) & (np.signbit(x) == np.signbit(y))
    bad = diff > 5e-6 + 5e-5 * np.abs(x)
    loc = np.flatnonzero(~same)
    return {
        "different": int(loc.size),
        "first": int(loc[0]) if loc.size else None,
        "outside": int(bad.sum()),
        "max": float(diff.max()),
        "count": int(x.size),
    }


def controls(old, new):
    require(identity(old) == identity(new), "changed inputs")
    for record in (old, new):
        repeat(record)
        for phase in [record["warmup"], record["warm"], *record["extra"]]:
            for field in ("losses", "values"):
                require(
                    json.dumps(phase[field]) == json.dumps(record["fit"][field]),
                    "non-identical repeated worker output",
                )
    x, y = old["fit"], new["fit"]
    changes = []
    for i, (a, b) in enumerate(zip(x["values"], y["values"], strict=True)):
        require(len(a) == len(b) and len(a), "legal width")
        if np.argmax(a) != np.argmax(b):
            changes.append((i, int(np.argmax(a)), int(np.argmax(b))))
    results = {
        "loss": check_array(x["losses"], y["losses"]),
        "q": check_array(np.concatenate(x["values"]), np.concatenate(y["values"])),
        **{
            k: check_array(old["model"][k], new["model"][k])
            for k in ("online", "target")
        },
    }
    reward = {
        k: new["quality"][k] - old["quality"][k] for k in ("mean", "start", "q_rmse")
    }
    require(all(math.isfinite(v) for v in reward.values()), "nonfinite quality")
    return results, changes, reward


def cost(row):
    timed = sorted(row["fit"]["times_ns"])
    require(len(timed) == BLOCK == 21 and timed[0] > 0, "bad timing")
    setup = row["header"]["setup_ns"]
    first = row["warmup"]["times_ns"][0]
    memory = row["memory"]["allocator"]
    return {
        "warm": timed[10] / 1e6,
        "p95": timed[19] / 1e6,
        "setup": setup / 1e6,
        "first": first / 1e6,
        "ready": (setup + first) / 1e6,
        "wall": row["total_ns"] / 1e6,
        "live": memory["live_bytes"] / 2**20,
        "reserved": memory["reserved_bytes"] / 2**20,
        "rss": row["host"]["resident_mib"],
        "peak": row["host"]["peak_mib"],
    }


def audit(root, jobs, phase):
    config = json.loads((root / "design.json").read_text())
    require(config["jobs"] == json.loads(json.dumps(jobs)), "changed grid")
    require(set(config["workers"]) == set(ARMS), "workers")
    require(len(set(config["workers"].values())) == 2, "one worker")
    require(len(config["affinity"]) == 2, "affinity")
    elapsed = (int((root / "end.txt").read_text()) - config["start"]) / 1e9
    print(config["device"], "wall seconds", round(elapsed, 3), "receipt", *digest(root))
    expected = set()
    paired = defaultdict(lambda: defaultdict(list))
    cells = defaultdict(list)
    absolute = defaultdict(list)
    maximum = defaultdict(float)
    seen, sizes, changed, outside = Counter(), Counter(), Counter(), Counter()
    moves = 0
    for group, tag, spec, order in jobs:
        pair = {}
        for name in order:
            path = root / f"{tag}-{name}.json.gz"
            expected.add(path)
            with gzip.open(path, "rt") as file:
                record = pair[name] = json.load(file)
            require(record["header"]["problem"]["spec"] == spec, "spec")
            require(len(record["fit"]["losses"]) == spec["steps"], "steps")
        old, new = (pair[name] for name in ARMS)
        diagnostics, choices, rewards = controls(old, new)
        moves += len(choices)
        for key, change in rewards.items():
            maximum[key] = max(maximum[key], abs(change))
        for key, check in diagnostics.items():
            sizes[key] += check["count"]
            seen[key] += int(check["different"] > 0)
            changed[key] += check["different"]
            outside[key] += check["outside"]
            maximum[key] = max(maximum[key], check["max"])
        if choices or any(check["different"] for check in diagnostics.values()):
            print(
                "delta", tag, spec["task"], spec["steps"], choices, rewards, diagnostics
            )
        a, b = cost(old), cost(new)
        kind = (
            "double"
            if spec["method"] == "double" and spec["sync"] == 8
            else ("sync1" if spec["sync"] == 1 else spec["method"])
        )
        for field in a:
            require(a[field] > 0 and b[field] > 0, "nonpositive cost")
            ratio = b[field] / a[field]
            paired[kind, field][group].append(ratio)
            absolute[kind, "base", field].append(a[field])
            absolute[kind, "candidate", field].append(b[field])
            if field == "warm":
                cells[kind, spec["steps"], spec["task"]].append(ratio)
                cells[kind, order[0]].append(ratio)
        if kind == "double":
            saved = a["warm"] - b["warm"]
            initial = b["ready"] - a["ready"]
            if saved > 0:
                cells[kind, "break_even_calls"].append(
                    max(1, 1 + math.ceil(initial / saved))
                )
            elif initial > 0:
                cells[kind, "no_payback"].append(tag)
    require(expected == set(root.glob("*.json.gz")), "unexpected records")
    print("sizes", dict(sizes), "moves", moves)
    print(
        "different fits",
        dict(seen),
        "different words",
        dict(changed),
        "outside",
        dict(outside),
    )
    print("maximum", dict(maximum))
    for key, ratios in cells.items():
        if key[1] == "no_payback":
            print("slower cold and warm", ratios)
        else:
            print(
                "cell",
                *key,
                len(ratios),
                round(median(ratios), 5),
                round(max(ratios), 5),
            )
    passed = True
    for (kind, field), by_group in paired.items():
        stats = sorted(geometric_mean(v) for v in by_group.values())
        n = len(stats)
        lo, hi = (stats[1], stats[-2]) if n == 12 else (stats[0], stats[-1])
        central = median(stats)
        ratios = [x for sub in by_group.values() for x in sub]
        limit = 1.15 if field not in ("warm", "p95") else 1.10
        flagged = sum(x > limit for x in ratios)
        if kind == "double" and field in ("warm", "p95"):
            require(all(len(v) == 6 for v in by_group.values()), "missing shape")
            passed &= (hi if n == 12 else central) < (0.95 if field == "warm" else 1.05)
        times = [median(absolute[kind, a, field]) for a in ARMS]
        print(
            kind,
            field,
            *(round(v, 6) for v in (central, lo, hi, *times, max(ratios))),
            flagged,
            "/",
            len(ratios),
        )
    status = {
        "exact": not any(changed.values()),
        "strict": not any(outside.values()),
        "decisions": moves == 0 and maximum["mean"] == maximum["start"] == 0,
        "timing": passed,
    }
    print("status", phase, status, flush=True)
    return status


if __name__ == "__main__":
    opts, assignments = args_for(argparse.ArgumentParser(description=__doc__))
    audit(opts.directory, assignments, opts.phase)
