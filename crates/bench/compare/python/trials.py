"""Collect complete-game trials, in order, without summarising or dropping runs.

Run next to arbolearn-compare and wide, or pass --bin-dir and --wide.
The JSON on stdout is also accepted by report.py on a different machine.
"""

import argparse
import hashlib
import json
import platform
import re
import subprocess
from pathlib import Path

FRESH = ("mcts", "mcts-puct", "mcts-uct", "mcts-zxqfl", "mctrust")
CONFIGS = (*FRESH, *(f"{name}+reuse" for name in FRESH[:3]))
SEED = 20261219
EVENTS = ("nr_throttled", "throttled_usec", "high", "oom_kill")


def schedule():
    """Twice through a balanced Latin square. Reverse the second cycle."""
    order = (0, 1, 7, 2, 6, 3, 5, 4)
    for cycle in range(2):
        for offset in range(8):
            indices = order if cycle == 0 else order[::-1]
            yield [CONFIGS[(offset + i) % 8] for i in indices]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kernel_version(release):
    """Keep the numeric Linux version without distribution or host suffixes."""
    match = re.match(r"\d+\.\d+(?:\.\d+)?", release)
    return match[0] if match else None


def pressure(before, after):
    """Only expose event deltas. Missing or reset counters give unknown pressure."""
    if any(k not in before or k not in after or after[k] < before[k] for k in EVENTS):
        return None
    return {k: after[k] - before[k] for k in EVENTS}


def counters():
    """Collect ancestor CPU throttling and memory pressure when visible."""
    try:
        return _read_counters()
    except (OSError, ValueError):
        # Cgroups may be hidden, disabled or reset while a run is in progress.
        return {}


def _read_counters():
    result = {}
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if not line.startswith("0::/"):
            continue
        base = Path("/sys/fs/cgroup")
        path = base / line[4:].lstrip("/")
        if ".." in path.parts:
            continue
        for group in (path, *path.parents):
            if group == base:
                break
            if not (group / "cpu.max").exists():
                continue
            if (group / "cpu.max").read_text().startswith("max "):
                continue
            for file in ("memory.events", "cpu.stat"):
                for stat in (group / file).read_text().splitlines():
                    key, value = stat.split()
                    if key in EVENTS:
                        result[key] = int(value)
            break
    return result


def wide_rows(executable):
    rows = []
    header, *lines = subprocess.check_output([executable], text=True).splitlines()
    if header != "engine width visits generated peak_bytes":
        raise ValueError(header)
    for line in lines:
        name, *values = line.split()
        rows.append([name, *map(int, values)])
    return rows


def run(binary, wide, workers, games, budget):
    data = {
        "schema": 2,
        "architecture": platform.machine(),
        "kernel": kernel_version(platform.release()),
        "python": platform.python_version(),
        "binary": sha(binary),
        "wide_binary": sha(wide),
        "workers": workers,
        "games": games,
        "budget": budget,
        "wide": wide_rows(wide),
        "blocks": [],
    }
    before = counters()
    for i, order in enumerate(schedule()):
        seed = SEED + 10000 * i
        block = {"seed": seed, "runs": []}
        for name in order:
            lib, _, reuse = name.partition("+")
            args = [binary, "selfplay", lib, str(workers), str(games), str(budget)]
            if reuse:
                args.append("--reuse")
            output = subprocess.check_output([*args, "--trial", str(seed)], text=True)
            block["runs"].append(json.loads(output))
        data["blocks"].append(block)
    data["pressure"] = pressure(before, counters())
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", default=Path(), type=Path)
    parser.add_argument("--wide", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--budget", type=int, default=800)
    args = parser.parse_args()
    if not 1 <= args.workers <= args.games < 10000 or args.budget <= 0:
        parser.error("need positive budget, 1 <= workers <= games < 10000")
    root = args.bin_dir.resolve()
    wide = (args.wide or root / "wide").resolve()
    results = run(
        root / "arbolearn-compare", wide, args.workers, args.games, args.budget
    )
    print(json.dumps(results, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
