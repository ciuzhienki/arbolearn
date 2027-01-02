# usage: review.py --records DIR [--collect | --retrained] [--sources]
"""Measure two CPU training paths and check the paired timing summary offline."""

import argparse
import hashlib
import json
import os
import platform
import statistics as st
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
USAGE = "review.py --records DIR [--collect | --retrained] [--sources]"
FILES = ("environment.json", "pairs.tsv")
CARGO = (
    "cargo test --offline --locked --release --manifest-path crates/burn/Cargo.toml "
    "--example average -- --exact tests::timed_training --ignored --nocapture --test-threads=1"
)
HEADER = "pair\taverage\ttrain_ns\tpolicy_ns\tfirst_ns\trepeat_ns"
SECTIONS = (
    "training",
    "policy",
    "first",
    "ready",
    "later_per_batch",
    "amortized_per_batch",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    entries = (HERE / "source.sha256").read_text().splitlines()
    for line in entries:
        expected, name = line.split("  ", 1)
        file = ROOT / name
        require(
            file.resolve().is_relative_to(ROOT) and digest(file) == expected,
            f"source drift in {name}",
        )
    require(
        entries and len(entries) == len(set(entries)),
        "empty or duplicate source inventory",
    )


def processor():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def collect(folder):
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "need an empty directory")
    sources()
    env = {
        "arch": platform.machine(),
        "processor": processor(),
        "system": platform.system(),
        "cargo": subprocess.check_output(["cargo", "--version"], text=True).strip(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "command": CARGO,
        "threads": 1,
        "seed": 11,
        "warmup_pairs": 8,
        "logical_cpus": os.cpu_count(),
        "initial_load_average": os.getloadavg() if hasattr(os, "getloadavg") else None,
        "measured_pairs": 64,
        "source": digest(HERE / "source.sha256"),
        "workload": "96 prepared DQN updates, four transitions each, 65 batches of two predictions.",
        "contention": "Shared host, no processor affinity.",
        "synchronization": "Updates return scalar losses. Policy values and exported parameters return to the host.",
    }
    with (folder / FILES[0]).open("x") as out:
        json.dump(env, out, sort_keys=True, indent=2)
        out.write("\n")
    run = subprocess.run(
        CARGO.split(),
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "RAYON_NUM_THREADS": "1"},
        check=False,
    )
    with (folder / FILES[1]).open("x") as out:
        print(HEADER, file=out)
        for line in run.stdout.splitlines():
            if "pair\t" in line:
                print(line.partition("pair\t")[2], file=out)
    run.check_returncode()
    sources()


def summary(data):
    header, *rows = data.splitlines()
    require(
        header == HEADER and len(rows) == 144,
        "expected eight warmup and 64 timing pairs",
    )
    times = [[], []]
    for i, row in enumerate(rows):
        pair, mode, a, b, c, d = map(int, row.split("\t"))
        require(
            pair == i // 2
            and mode == (pair + pair // 2 + i) % 2
            and min(a, b, c, d) > 0,
            "invalid timing or order",
        )
        if pair >= 8:
            times[mode].append((a, b, c, a + b + c, d / 64, (a + b + c + d) / 65))
    result = [
        "phase\tlast_us\tmean_us\tchange_pct\tlow_pct\thigh_pct\tlast_first_pct\tmean_first_pct\tworst_pct"
    ]
    for k, name in enumerate(SECTIONS):
        x, y = ([row[k] for row in arm] for arm in times)
        effects = sorted(
            100 * ((y[i] + y[i + 1]) / (x[i] + x[i + 1]) - 1) for i in range(0, 64, 2)
        )
        ratios = [100 * (b / a - 1) for a, b in zip(x, y, strict=True)]
        limits = (effects[9], effects[22]) if name == "ready" else (None, None)
        row = (
            st.median(x) / 1000,
            st.median(y) / 1000,
            st.median(effects),
            *limits,
            *(
                st.median(r for j, r in enumerate(ratios) if (j + j // 2) % 2 == first)
                for first in (0, 1)
            ),
            max(ratios),
        )
        result.append(
            name + "\t" + "\t".join("" if v is None else f"{v:.6f}" for v in row)
        )
    return "\n".join(result) + "\n"


def review(folder, fresh=False):
    require(
        folder.is_dir() and {p.name for p in folder.iterdir()} == set(FILES),
        "missing or extra timing records",
    )
    require(
        all((folder / p).is_file() and not (folder / p).is_symlink() for p in FILES),
        "invalid timing file",
    )
    if not fresh:
        manifest = "".join(f"{digest(folder / p)}  {p}\n" for p in FILES)
        require(manifest == (HERE / "records.sha256").read_text(), "changed records")
    env = json.loads((folder / FILES[0]).read_text())
    require(
        env["source"] == digest(HERE / "source.sha256")
        and env["command"] == CARGO
        and [env[k] for k in ("seed", "warmup_pairs", "measured_pairs", "threads")]
        == [11, 8, 64, 1]
        and all(
            env[k]
            for k in (
                "arch",
                "processor",
                "system",
                "cargo",
                "rustc",
                "contention",
                "synchronization",
                "workload",
            )
        ),
        "changed setup",
    )
    table = summary((folder / FILES[1]).read_text())
    if not fresh:
        require(table == (HERE / "costs.tsv").read_text(), "changed timing summary")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(usage=USAGE)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--sources", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--collect", action="store_true")
    group.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    try:
        if args.collect:
            collect(args.records)
        elif args.sources:
            sources()
        table = review(args.records, args.collect or args.retrained)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    if args.collect or args.retrained:
        print(table, end="")
    else:
        print("Verified 64 timing pairs and six timing summaries.")
