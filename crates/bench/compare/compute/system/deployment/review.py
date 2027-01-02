# usage: python3 -BS review.py --records DIR [--build DIR | --retrained] [--sources]
"""Check every timing pair, score, exploration draw, and resulting stream state."""

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import resource
import runpy
import struct
import subprocess
import time
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
Draw = runpy.run_path(str(HERE.parents[1] / "transfer/replay.py"))["Draw"]
FILES = ("environment.json", "trace.txt.gz")
PHASES = ("import", "freeze", "first", "ready", "later", "amortized")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(check):
    lock = HERE / "source.sha256"
    if check:
        for file in (lock, HERE / "rust.sha256"):
            for line in file.read_text().splitlines():
                digest, name = line.split("  ", 1)
                require(sha(ROOT / name) == digest, f"changed source {name}")
    return sha(lock)


def check_trace(trace, size, seed):
    data = bytes.fromhex(trace)
    require(len(data) == 960, "wrong trace length")
    batch = data[:32]
    require(data[:544] == batch * 17, "repeated score mismatch")
    single = struct.unpack(">4d", data[544:576])
    require(
        all(map(math.isfinite, (*struct.unpack(">4d", batch), *single))), "nonfinite"
    )
    draws = Draw(seed)
    for j, row in enumerate(struct.iter_unpack(">Qd4Q", data[576:])):
        k = j % 2
        scores = single[2 * k : 2 * k + 2]
        best = [a for a, q in enumerate(scores) if q == max(scores)]
        choices = [0, 1] if draws(4) == 0 else best
        slot = choices[draws(len(choices))]
        action = 0 if slot else (1 if k == 0 else (2, 15)[size])
        probability = 0.125 + (0.75 / len(best) if slot in best else 0)
        require(
            row == (action, probability, *draws.words),
            "action, probability, or RNG mismatch",
        )


def parse(text):
    rows = iter(text.splitlines())
    code, *sizes = next(rows, "").split()
    require(
        code == "H" and len(sizes) == 3 and min(map(int, sizes)) > 0,
        "missing type sizes",
    )
    setup = [[], []]
    cells = {(s, k): [] for s in (0, 1) for k in (0, 1)}
    proof = hashlib.sha256()
    for i in range(36):
        for s in (i % 2, 1 - i % 2):
            tag, index, size, prep, payload = next(rows, "").split()
            require(
                (tag, int(index), int(size)) == ("F", i, s)
                and int(prep) > 0
                and int(payload) == 8 * (99, 6288)[s],
                "bad preparation",
            )
            if i >= 4:
                setup[s].append(int(prep))
            first = Draw(7100 + 2 * i + s)(2)
            for k in (first, 1 - first):
                order = Draw(8100 + 4 * (i // 2) + 2 * s + k)(2) ^ (i % 2)
                times = {}
                paired = None
                for a in (order, 1 - order):
                    code, kind, arm, load, build, one, later, trace = next(
                        rows, ""
                    ).split()
                    require(
                        (code, int(kind), int(arm)) == ("D", k, a),
                        "wrong execution order",
                    )
                    x, y, z, r = map(int, (load, build, one, later))
                    require(min(x, y, z, r) > 0, "invalid duration")
                    times[a] = (x, y, z, x + y + z, r / 16, (x + y + z + r) / 17)
                    check_trace(trace, s, 9100 + 2 * i + s)
                    require(paired is None or paired == trace, "policy mismatch")
                    paired = trace
                    proof.update(f"{i} {s} {k} {a} {trace}\n".encode("ascii"))
                if i >= 4:
                    cells[s, k].append((order, times[0], times[1]))
    require(next(rows, None) is None, "extra timing record")
    return sizes, setup, cells, proof.hexdigest()


def effects(pairs, phase):
    old, direct = ([pair[arm][phase] for pair in pairs] for arm in (1, 2))
    delta = [b - a for a, b in zip(old, direct, strict=True)]
    savings = [-100 * d / a for d, a in zip(delta, old, strict=True)]
    blocks = sorted(
        -100 * sum(delta[j : j + 2]) / sum(old[j : j + 2]) for j in range(0, 32, 2)
    )
    orders = [
        median(x for x, row in zip(savings, pairs, strict=True) if row[0] == a)
        for a in (0, 1)
    ]
    limits = (blocks[2], blocks[13]) if PHASES[phase] == "ready" else (None, None)
    return (
        *(median(x) / 1000 for x in (old, direct, delta)),
        median(blocks),
        *limits,
        *orders,
        median(savings[:16]),
        median(savings[16:]),
        min(savings),
    )


def summary(data, env):
    sizes, setup, cells, proof = parse(data)
    receipt = "arch\tmlp_B\tdqn_B\tpolicy_B\tsmall_prep_us\tmedium_prep_us\tdecisions_sha256\tworker_sha256\n"
    prep = [f"{median(row) / 1000:.6f}" for row in setup]
    receipt += "\t".join([env["arch"], *sizes, *prep, proof, env["worker"]]) + "\n"
    output = [
        "size\tkind\tphase\tlegacy_us\tdirect_us\tdelta_us\tsaving_pct\tlow_pct\thigh_pct\tlegacy_first_pct\tdirect_first_pct\tearly_pct\tlate_pct\tworst_pct"
    ]
    for (size, kind), pairs in cells.items():
        label = ("small", "medium")[size] + "\t" + ("last", "mean")[kind]
        for j, phase in enumerate(PHASES):
            values = effects(pairs, j)
            fields = ["" if v is None else f"{v:.6f}" for v in values]
            output.append("\t".join([label, phase, *fields]))
    return receipt, "\n".join(output) + "\n"


def cpu():
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    return used.ru_utime + used.ru_stime


def collect(build, folder):
    folder.mkdir(parents=True, exist_ok=False)
    require(
        (build / "rust.sha256").read_bytes() == (HERE / "rust.sha256").read_bytes(),
        "wrong build",
    )
    program = (build / "worker").resolve()
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    processor = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.machine(),
    )
    env = {
        "arch": platform.machine(),
        "processor": processor,
        "system": platform.system(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "cargo": subprocess.check_output(["cargo", "--version"], text=True).strip(),
        "core": core,
        "load": os.getloadavg(),
        "nice": os.nice(0),
        "flags": "default CPU release, rustc -Copt-level=3, one pinned CPU, one Rayon worker",
        "timing": "Shared host. Each score read returns to the host. Exclude logging and exploration.",
        "source": source(True),
        "worker": sha(program),
    }
    start, used = time.monotonic_ns(), cpu()
    run = subprocess.run(
        [program],
        stdout=subprocess.PIPE,
        check=False,
        env=os.environ | {"RAYON_NUM_THREADS": "1"},
    )
    env.update(wall_ns=time.monotonic_ns() - start, cpu_seconds=cpu() - used)
    (folder / FILES[0]).write_text(json.dumps(env, indent=2, sort_keys=True) + "\n")
    (folder / FILES[1]).write_bytes(gzip.compress(run.stdout, mtime=0))
    run.check_returncode()
    require(
        sha(program) == env["worker"] and source(True) == env["source"], "changed build"
    )


def review(folder, fresh=False, sources=False):
    require(
        folder.is_dir() and {p.name for p in folder.iterdir()} == set(FILES),
        "missing or extra records",
    )
    require(
        all((folder / f).is_file() and not (folder / f).is_symlink() for f in FILES),
        "invalid record",
    )
    if not fresh:
        manifest = "".join(f"{sha(folder / f)}  {f}\n" for f in FILES)
        require(manifest == (HERE / "records.sha256").read_text(), "changed archive")
    env = json.loads((folder / FILES[0]).read_text())
    require(
        env["source"] == source(sources)
        and len(bytes.fromhex(env["worker"])) == 32
        and min(env["wall_ns"], env["cpu_seconds"]) > 0,
        "incorrect metadata",
    )
    with gzip.open(folder / FILES[1], "rt", encoding="ascii") as data:
        receipt, table = summary(data.read(), env)
    if not fresh:
        require(receipt == (HERE / "receipt.tsv").read_text(), "different receipt")
        require(table == (HERE / "summary.tsv").read_text(), "different costs")
    return receipt, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--sources", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", type=Path)
    mode.add_argument("--retrained", action="store_true")
    args = parser.parse_args()
    if args.build:
        collect(args.build, args.records)
    check = args.build is not None or args.retrained
    receipt, table = review(args.records, check, args.sources or check)
    if args.retrained:
        original = (HERE / "receipt.tsv").read_text().splitlines()[1].split()
        require(
            original[6] == receipt.splitlines()[1].split()[6],
            "different trace on replay",
        )
    print(
        receipt + table if check else "Verified 144 deployment pairs and 24 cost rows.",
        end="\n",
    )
