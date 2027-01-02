"""Compare two eager CUDA q_control binaries. Each timer covers a fresh fit.

Use --review DIR on the saved run. Paired ratios are candidate / reference. The train reply describes the last fit of its block. Verify runs a separate fit and exports both networks. Queries and scoring run outside the timer.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import signal
import struct
import subprocess
import sys
from pathlib import Path
from statistics import fmean, median

TASKS = {"lake": (17, 31), "inventory": (1, 33), "cliff": (128, 127)}
CASES = [(task, method) for task in TASKS for method in ("dqn", "double")]
ARMS = ("reference", "candidate")
WARM, COUNT = 3, 41
BASE = {
    "engine": "rolling",
    "boundary": "fit",
    "inference": "resident",
    "defer_losses": True,
    "steps": 64,
    "group_steps": 8,
    "sync": 7,
    "rate": 0.004,
    "gamma": 0.95,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encoded(x):
    return json.dumps(
        x, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode()


def digest(x):
    return hashlib.sha256(encoded(x)).hexdigest()


def files(paths):
    result = {}
    for mode, path in paths.items():
        with path.open("rb") as f:
            result[mode] = hashlib.file_digest(f, "sha256").hexdigest()
    require(len(set(result.values())) == 2, "expected two distinct binaries")
    return result


def panel(n):
    rng = random.Random(71905)
    starts = {case: rng.sample(range(n), n // 2) for case in CASES}
    for i in range(n):
        for task, method in rng.sample(CASES, len(CASES)):
            batch, hidden = TASKS[task]
            spec = BASE | {
                "task": task,
                "method": method,
                "seed": 8501 + i,
                "batch": batch,
                "hidden": hidden,
            }
            order = ARMS if i in starts[task, method] else ARMS[::-1]
            yield spec, list(order)


def finite(xs, length):
    require(
        len(xs) == length
        and all(type(x) in (int, float) and math.isfinite(x) for x in xs),
        "wrong length or non-finite array",
    )


def bits(values):
    return struct.pack(f"<{len(values)}f", *values)


def flat(rows):
    return [v for row in rows for v in row]


def validate_header(header, spec):
    require(
        header["backend"] == "gpu"
        and header["model_transfer"] is False
        and header["host_memory"] is True,
        "requires resident Linux CUDA training",
    )
    build = header["build"]
    for k in (
        "profile_rolling",
        "cube_adam",
        "cube_blas",
        "cube_root",
        "checked_gradients",
        "eager_cuda",
        "grouped_adam",
        "grouped_refresh",
    ):
        require(build[k] is True, f"expected {k}")
    for k in ("debug_assertions", "fusion", "autotune", "cube_lt", "mlp_plan"):
        require(build[k] is False, f"unexpected {k}")
    problem = header["problem"]
    require(
        problem["spec"] == spec
        and len(problem["samples"]) == spec["steps"] * spec["batch"],
        "unexpected workload",
    )
    live, legal = problem["live"], problem["legal"]
    width = 5 if spec["task"] == "inventory" else 4
    require(
        live
        and live == [i for i, row in enumerate(legal) if row]
        and header["host_head"] == [len(live), width],
        "wrong head",
    )
    require(len(problem["features"]) == len(legal), "wrong feature count")
    size = (len(legal) + 1) * spec["hidden"] + (spec["hidden"] + 1) * width
    finite(header["weights"], size)
    return {
        "replay": digest({k: v for k, v in problem.items() if k != "spec"}),
        "initial": digest(header["weights"]),
        "size": size,
        "build": build,
        "live": live,
        "legal": [legal[i] for i in live],
        "host_head": header["host_head"],
    }


def validate_fit(fit, fixture, count):
    times = fit["times_ns"]
    require(
        len(times) == count and all(type(t) is int and t > 0 for t in times),
        "invalid timer",
    )
    finite(fit["losses"], BASE["steps"])
    for row, actions in zip(fit["values"], fixture["legal"], strict=True):
        finite(row, len(actions))


def worker(binary, spec, mode, first):
    # One process on the GPU at a time. Always reap it on failures or timeout.
    argv = ["q_control", encoded(spec).decode(), "--serve"]
    with subprocess.Popen(
        argv,
        executable=binary,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as p:

        def call(request=None):
            if request is not None:
                print(json.dumps(request, allow_nan=False), file=p.stdin, flush=True)
            line = p.stdout.readline()
            require(line, f"{mode} exited before reply")
            return json.loads(line)

        try:
            signal.alarm(150)
            header = call()
            fixture = validate_header(header, spec)
            warm = call({"train": WARM})
            fit = call({"train": COUNT})
            memory = call("memory")
            host = call("host_memory")
            weights = call("verify")
            quality = call({"score": fit["values"]})
            result = {
                "fixture": fixture,
                "setup_ns": header["setup_ns"],
                "warm": warm,
                "fit": fit,
                "weights": weights,
                "quality": quality,
                "allocator": memory["allocator"],
                "peak_mib": host["peak_mib"],
            }
            if first is not None:
                # Both policies are evaluated again by the same exact Rust evaluator.
                values = [first["fit"]["values"], fit["values"]]
                if mode == "reference":
                    values.reverse()
                result["scores"] = [call({"score": v}) for v in values]
                result["change"] = call({"compare": values})
            p.stdin.close()
            require(p.wait() == 0, f"{mode} worker failed")
            return result
        finally:
            signal.alarm(0)
            if p.poll() is None:
                p.kill()


def check(row):
    a, b = [row[key] for key in ARMS]
    fixture = a["fixture"]
    require(
        fixture == b["fixture"], "different features, replay, head or initialization"
    )
    issues = []
    for mode in ARMS:
        arm = row[mode]
        require(
            type(arm["setup_ns"]) is int and arm["setup_ns"] > 0, "invalid setup time"
        )
        validate_fit(arm["warm"], fixture, WARM)
        validate_fit(arm["fit"], fixture, COUNT)
        for field in ("online", "target"):
            finite(arm["weights"][field], fixture["size"])
            if digest(arm["weights"][field]) == fixture["initial"]:
                issues.append(f"{mode}: {field} did not train")
        finite([arm["quality"][k] for k in ("mean", "start", "q_rmse")], 3)
        for field, project in (("losses", list), ("values", flat)):
            if bits(project(arm["warm"][field])) != bits(project(arm["fit"][field])):
                issues.append(f"{mode}: repeated {field} changed")
    for name, values in (
        ("loss", [x["fit"]["losses"] for x in (a, b)]),
        ("Q", [flat(x["fit"]["values"]) for x in (a, b)]),
        ("online", [x["weights"]["online"] for x in (a, b)]),
        ("target", [x["weights"]["target"] for x in (a, b)]),
    ):
        x, y = values
        if bits(x) != bits(y):
            first = next(
                i for i, (u, v) in enumerate(zip(x, y)) if bits([u]) != bits([v])
            )
            gap = max(abs(u - v) for u, v in zip(x, y, strict=True))
            issues.append(f"{name}[{first}] max_delta={gap:.9g}")
    scorer = row[row["order"][-1]]
    require(scorer["scores"] == [a["quality"], b["quality"]], "evaluator mismatch")
    if scorer["change"]["states"] or a["quality"] != b["quality"]:
        issues.append("policy or MDP score changed")
    return issues


def p95(samples):
    return sorted(samples)[(95 * len(samples) - 1) // 100]


def summarize(rows):
    result = {}
    for tag, quantile in (("p50", median), ("p95", p95)):
        left, right = [
            [quantile(x[arm]["fit"]["times_ns"]) for x in rows] for arm in ARMS
        ]
        ratios = [r / l for l, r in zip(left, right, strict=True)]
        result[tag] = {
            "ms": [round(median(a) / 1e6, 5) for a in (left, right)],
            "paired": round(median(ratios), 5),
            "lower": sum(v < 1 for v in ratios),
        }
        if tag == "p50":
            count = rows[0]["spec"]["batch"] * BASE["steps"]
            result["rows_s"] = [round(count * 1e9 / median(a)) for a in (left, right)]
    result["setup_ms"] = [
        round(median(r[a]["setup_ns"] for r in rows) / 1e6, 3) for a in ARMS
    ]
    result["peak_rss_mib"] = [
        max(r[a]["peak_mib"] or 0 for r in rows) or None for a in ARMS
    ]
    result["reserved_mib"] = [
        max((r[a]["allocator"] or {}).get("reserved_bytes", 0) / 2**20 for r in rows)
        or None
        for a in ARMS
    ]
    result["quality"] = {
        k: round(fmean(r["reference"]["quality"][k] for r in rows), 7)
        for k in ("start", "mean", "q_rmse")
    }
    return result


def report(folder):
    manifest = json.loads((folder / "run.json").read_bytes())
    require(
        manifest["count"] == COUNT and manifest["warmup"] == WARM, "different timing"
    )
    require(manifest["seeds"] in (2, 6, 8), "unexpected number of seeds")
    require(len(set(manifest["binaries"].values())) == 2, "identical workers")
    hashes = manifest["trials"]
    require(len(hashes) == manifest["seeds"] * len(CASES), "incomplete run")
    groups = {case: [] for case in CASES}
    fixtures = {}
    failed = set()
    builds = set()
    for i, (spec, order) in enumerate(panel(manifest["seeds"])):
        raw = gzip.decompress((folder / f"{i:03}.json.gz").read_bytes())
        require(hashlib.sha256(raw).hexdigest() == hashes[i], f"changed trial {i}")
        row = json.loads(raw)
        require((row["spec"], row["order"]) == (spec, order), "unexpected trial")
        key = spec["task"], spec["method"]
        groups[key].append(row)
        fixture = row["reference"]["fixture"]
        builds.add(digest(fixture["build"]))
        pair = spec["task"], spec["seed"]
        require(
            fixtures.setdefault(pair, fixture) == fixture,
            "replay changed across methods",
        )
        issues = check(row)
        if issues:
            failed.add(key)
            print(*key, spec["seed"], issues, file=sys.stderr)
    require(len(builds) == 1, "build settings changed")
    print("Reference then candidate. Times per fit. Ratios are paired by seed.")
    for key, rows in groups.items():
        print(*key, "WITHHELD" if key in failed else json.dumps(summarize(rows)))
    require(not failed, "numerical differences retained")
    print(
        f"{len(hashes)} pairs matched all f32 losses, final Q values, online and target weights, policies and MDP scores."
    )


def gpu():
    def query(name):
        return subprocess.check_output(
            ["nvidia-smi", "--query-" + name, "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()

    info = query("gpu=name,driver_version")
    require(info.startswith("NVIDIA A16,") and "\n" not in info, "expected one A16")
    require(not query("compute-apps=pid"), "another GPU process is active")
    return info


def abort(sig, frame):
    raise TimeoutError(f"worker interrupted (signal {sig})")


def run(paths, folder, seeds):
    signal.signal(signal.SIGALRM, abort)
    signal.signal(signal.SIGTERM, abort)
    for key in ("CUDA_LAUNCH_BLOCKING", "MCTS_BENCH_PROFILE", "CUBECL_TRACE_GUARDS"):
        require(key not in os.environ, f"unset {key}")
    hashes = files(paths)
    info = gpu()
    folder.mkdir()
    manifest = {
        "seeds": seeds,
        "count": COUNT,
        "warmup": WARM,
        "gpu": info,
        "binaries": hashes,
        "controller": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "trials": [],
    }
    (folder / "run.json").write_bytes(encoded(manifest) + b"\n")
    for i, (spec, order) in enumerate(panel(seeds)):
        print(i + 1, spec["task"], spec["method"], spec["seed"], order[0], flush=True)
        row = {"spec": spec, "order": order}
        for mode in order:
            row[mode] = worker(paths[mode], spec, mode, row.get(order[0]))
        raw = encoded(row)
        (folder / f"{i:03}.json.gz").write_bytes(gzip.compress(raw, mtime=0))
        manifest["trials"].append(hashlib.sha256(raw).hexdigest())
        issues = check(row)
        if issues:
            print("mismatch", issues, file=sys.stderr, flush=True)
        require(info == gpu(), "device changed")
    require(files(paths) == hashes, "worker executable changed")
    (folder / "run.json").write_bytes(encoded(manifest) + b"\n")
    report(folder)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", nargs="*", type=Path, metavar="PATH")
    cli.add_argument("--review", type=Path, help="check an existing run offline")
    cli.add_argument("--seeds", type=int, choices=[2, 6, 8], default=6)
    args = cli.parse_args()
    if args.review and not args.inputs:
        report(args.review)
    elif not args.review and len(args.inputs) == 3:
        ref, candidate, folder = args.inputs
        run(
            {
                "reference": ref.resolve(strict=True),
                "candidate": candidate.resolve(strict=True),
            },
            folder,
            args.seeds,
        )
    else:
        cli.error("use REFERENCE CANDIDATE NEW_DIR or --review DIR")


if __name__ == "__main__":
    main()
