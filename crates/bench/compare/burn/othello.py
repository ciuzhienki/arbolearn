"""Paired CPU timing for ordinary Burn residual Othello fits on Linux."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))
from _timing import p95

CORPUS = "afdfaacdc1467ca944fba347f71966afd0758836a70d8c3c3b1a8e7a1d8f49df"
OUTPUTS = ("first", "final", "losses")
THREADS = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)

# Measure each fresh process from an identical small interpreter. Linux peak
# RSS can include pages inherited on exec. Keep the launcher's RSS as a check.
LAUNCH = """
import os, sys
pid = os.posix_spawn(sys.argv[1], sys.argv[1:], os.environ)
try:
    with open('/proc/self/status') as status:
        floor = next(int(x.split()[1]) for x in status if x.startswith('VmRSS:'))
finally:
    _, status, usage = os.wait4(pid, 0)
print('worker_rss_kib', usage.ru_maxrss, floor, file=sys.stderr)
sys.exit(os.waitstatus_to_exitcode(status))
"""


def schedule():
    for i in range(4):
        yield "AA", 91000 + i
        if i < 3:
            for seed in (92000 + 2 * i, 92001 + 2 * i):
                yield "AB", seed
                yield "BA", seed


def corpus(source):
    cases = json.loads(source.read_bytes())
    # Select the two slices without moving any holdout positions into training.
    data = (
        json.dumps(cases[:128] + cases[-32:], separators=(",", ":")) + "\n"
    ).encode()
    if len(cases) != 1000 or hashlib.sha256(data).hexdigest() != CORPUS:
        raise ValueError("expected the solved panel from 1000 positions and seed 2026")
    return data


def worker(binary, data, seed):
    cmd = [sys.executable, "-I", "-S", "-B", "-c", LAUNCH, binary]
    cmd += ["--benchmark-training", data, "32", "8", "1", "1", "roots", "12"]
    cmd += ["--init-seed", str(seed), "--shuffle-seed", str(seed + 10000)]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-2000:])
    log = proc.stderr.decode()
    ((hits, regret),) = re.findall(
        r"(?m)^Burn, (\d+)/32 optimal, mean regret ([\d.]+)$", log
    )
    ((peak, floor),) = re.findall(r"(?m)^worker_rss_kib (\d+) (\d+)$", log)
    record = json.loads(proc.stdout)
    ms = record.pop("ms")
    outputs = {k: record.pop(k) for k in OUTPUTS}
    expected = {
        "trainer": "Burn",
        "source": "roots",
        "init_seed": seed,
        "shuffle_seed": seed + 10000,
        "width": 8,
        "blocks": 1,
        "holdout": 32,
        "rate": 0.001,
        "epsilon": 1e-5,
        "preparation_ms": 0,
    }
    batches = record["policy_batches"]
    if not (
        expected.items() <= record.items()
        and len(batches) == len(outputs["losses"]) == 4
        and batches == record["value_batches"]
        and sorted(i for row in batches for i in row) == list(range(128))
        and all(len(row) == 32 for row in batches)
        and len(outputs["first"]) == len(outputs["final"]) == 35088
        and len(record["weights"]) == 35088
        and len(ms) == 13
        and all(math.isfinite(t) and t > 0 for t in ms)
        and all(math.isfinite(v) for field in outputs.values() for v in field)
        and int(hits) <= 32
        and math.isfinite(float(regret))
    ):
        raise ValueError("unexpected ordinary Burn fit")
    # Cover initial weights, labels, features, optimizer settings, and batch order.
    inputs = json.dumps(record, sort_keys=True, allow_nan=False).encode()
    stats = {
        "cold_ms": ms[0],
        "warm_ms": ms[1:],
        "peak_rss_kib": int(peak),
        "launcher_rss_kib": int(floor),
        "optimal": int(hits),
        "mean_regret": float(regret),
    }
    return stats, outputs, hashlib.sha256(inputs).hexdigest()


def compare(paths, data, order, seed):
    trials = [worker(paths[k], data, seed) for k in order]
    if order == "BA":
        trials.reverse()
    (a, x, digest), (b, y, other) = trials
    if digest != other:
        raise ValueError("input records differ")
    comparison = {"input_sha256": digest}
    for key in OUTPUTS:
        left, right = x[key], y[key]
        comparison[key] = {
            "max_abs": max(abs(u - v) for u, v in zip(left, right, strict=True)),
            "f32_bit_differences": sum(
                struct.pack("<f", u) != struct.pack("<f", v)
                for u, v in zip(left, right, strict=True)
            ),
        }
    return {
        "order": order,
        "init_seed": seed,
        "shuffle_seed": seed + 10000,
        "workers": [a, b],
        "comparison": comparison,
        "exact": all(comparison[k]["f32_bit_differences"] == 0 for k in OUTPUTS),
        "same_holdout": all(a[k] == b[k] for k in ("optimal", "mean_regret")),
    }


def summarize(pairs):
    by_order = {order: [] for order in ("AA", "AB", "BA")}
    seen = {}
    cross = []
    for item, (order, seed) in zip(pairs, schedule(), strict=True):
        digest = item["comparison"]["input_sha256"]
        identity = item["order"], item["init_seed"], item["shuffle_seed"]
        if (
            identity != (order, seed, seed + 10000)
            or seen.setdefault(seed, digest) != digest
        ):
            raise ValueError("order or replay mismatch")
        a, b = item["workers"]
        by_order[order].append(median(b["warm_ms"]) / median(a["warm_ms"]))
        if order != "AA":
            cross.append((a, b))
    if len(set(seen.values())) != 10:
        raise ValueError("duplicate replay across seeds")
    ab, ba = by_order["AB"], by_order["BA"]
    # One vote per seed. Both orders use the same initialization and shuffle.
    ratios = [math.sqrt(x * y) for x, y in zip(ab, ba, strict=True)]

    def pooled(workers):
        times = [t for w in workers for t in w["warm_ms"]]
        return {
            "cold_ms": median(w["cold_ms"] for w in workers),
            "warm_ms": median(times),
            "p95_ms": p95(times),
            "roots_per_s": 128000 * len(times) / sum(times),
            "peak_rss_kib": median(w["peak_rss_kib"] for w in workers),
            "mean_optimal": sum(w["optimal"] for w in workers) / len(workers),
            "mean_regret": sum(w["mean_regret"] for w in workers) / len(workers),
            "near_floor": sum(
                w["peak_rss_kib"] <= w["launcher_rss_kib"] + 1024 for w in workers
            ),
        }

    return {
        "by_order": {k: median(v) for k, v in by_order.items()},
        "ratio_by_seed": ratios,
        "median_ratio": median(ratios),
        "workers": [pooled(group) for group in zip(*cross, strict=True)],
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "positions", type=Path, help="endgames-14.json from the 1,000-position panel"
    )
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    paths = {
        "A": args.stock.resolve(strict=True),
        "B": args.candidate.resolve(strict=True),
    }
    digests = {k: digest(v) for k, v in paths.items()}
    if digests["A"] == digests["B"]:
        parser.error("supply distinct stock and candidate executables")
    os.sched_setaffinity(0, {args.cpu})
    os.environ.update({name: "1" for name in THREADS})
    with tempfile.TemporaryDirectory() as directory:
        data = Path(directory) / "positions.json"
        data.write_bytes(corpus(args.positions))
        pairs = [compare(paths, data, order, seed) for order, seed in schedule()]
    result = {
        "machine": platform.machine(),
        "cpu": args.cpu,
        "binary_sha256": digests,
        "corpus_sha256": CORPUS,
        "pairs": pairs,
        "summary": summarize(pairs),
    }
    print(json.dumps(result, allow_nan=False))
    return 0 if all(p["exact"] and p["same_holdout"] for p in pairs) else 1


if __name__ == "__main__":
    sys.exit(main())
