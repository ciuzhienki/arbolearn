"""Compare the screen with both earlier hosts and rebuild its three tables."""

import argparse
import hashlib
import sys
from pathlib import Path
from statistics import median

from worker import HERE, SWEEP, verify

sys.path.append(str(SWEEP.parent))

from sweep import review as prior
from sweep.review import fmt, header, line, require

# Projecting either original replication record by common() gives this digest.
ORACLE = "0eee797721a7779e7d77336acf793c7b9a7c0fbc77d7b0d7a6ffbd05bc244b7f"


def common(data):
    output = hashlib.sha256()
    for row in data.splitlines():
        if not row.startswith(b"result\t"):
            fields = row.split(b"\t")
            row = b"\t".join(fields[:7] + fields[8:10] + fields[13:15])
        output.update(row + b"\n")
    return output.hexdigest()


def workload(model, limit, first):
    # Columns 10 and 12 replace the earlier reverse-index counters.
    probes, flags, checked = map(int, first[10:13])
    normalized = first[:10] + ["0", first[11], "0", first[13]]
    calls, residual, memory, fanout = prior.work(model, limit, normalized)
    live, terminals, *_ = prior.MODELS[model]
    states = live + terminals
    require(calls == max(3, 131072 // (live * fanout * limit)), "call count")
    require(flags == (0 if limit == 1 else states), "one byte per state")
    sweeps, backups = int(first[4]), int(first[7])
    passes, rest = divmod(checked, states)
    require(not rest and 0 <= passes <= sweeps, "partial pass")
    require(probes >= live * passes and (passes > 0 or not probes), "probe count")
    require(backups >= live * (1 + sweeps - passes), "full pass skipped rows")
    if limit == 1:
        require(not passes, "short solve")
    elif model.startswith("chain"):
        require(passes == sweeps and probes == live * sweeps, "chain scan")
    elif model in ("ring", "islands"):
        per_pass = 2 * live - 1 if model == "ring" else live
        require(passes == sweeps - 1 and probes == per_pass * passes, "cycle scan")
    return calls, residual, memory


def summarize(data):
    require(common(data) == ORACLE, "mismatch with original x86-64 and Arm results")
    rows = iter(row.split("\t") for row in data.decode("ascii").splitlines())
    timings = header(
        "model limit reference calls ns_reference ns_forward median "
        "low high min max block1 block2 block3 block4"
    )
    costs = header(
        "model limit live sweeps residual native forward topological max_gap "
        "checked_rows probes flags_B table_B"
    )
    gates = header("model limit timing_test timing_pass memory_pass")
    failures = []
    solves = 0
    totals = [0, 0, 0]
    for model in prior.MODELS:
        for limit in (1, 4, 4096):
            key = (model, limit)
            result = next(rows)
            group = [next(rows) for _ in range(24)]
            first = group[0]
            for i, row in enumerate(group):
                require(
                    len(row) == 18 and row[:14] == first[:14] and int(row[14]) == i,
                    "inconsistent counts or ordering",
                )
            calls, residual, memory = workload(*key, first)
            size = prior.detail(result, *key, residual)
            costs.append(
                line(*key, first[1], *first[4:10], first[12], first[10], memory, size)
            )
            times = [list(map(int, row[-3:])) for row in group]
            require(all(x > 0 for t in times for x in t), "elapsed time")
            solves += 24 * calls
            for j in range(3):
                totals[j] += sum(t[j] for t in times)
            for idx, label in [(0, "native"), (2, "topological")]:
                stats = prior.statistic([t[idx] / t[1] for t in times])
                ns = [median(t[j] for t in times) / calls for j in (idx, 1)]
                timings.append(line(*key, label, calls, *map(fmt, [*ns, *stats])))
                if idx == 0:
                    test, passed = prior.gate(*key, *stats[:2])
                    gates.append(line(*key, test, int(passed), int(memory <= size)))
                    if not passed or memory > size:
                        failures.append(key)
    require(next(rows, None) is None, "unexpected records")
    print(f"{solves} solves per method, native/forward/topological ns {totals}")
    print(f"Failed gates {failures}")
    return {"timings.tsv": timings, "costs.tsv": costs, "gates.tsv": gates}


def records(folder, fresh=False):
    require({p.name for p in folder.iterdir()} == {"native.tsv"}, "record set")
    data = (folder / "native.tsv").read_bytes()
    if not fresh:
        digest = hashlib.sha256(data).hexdigest()
        require(
            (HERE / "records.sha256").read_text() == f"{digest}  native.tsv\n",
            "record hash mismatch",
        )
    return summarize(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, help="export a new timing comparison")
    args = parser.parse_args()
    verify()
    tables = records(args.records, args.fresh is not None)
    if args.fresh:
        args.fresh.mkdir(parents=True)
    for name, lines in tables.items():
        text = "".join(lines)
        if not args.fresh or name == "costs.tsv":
            require((HERE / name).read_text() == text, f"changed summary {name}")
        if args.fresh:
            (args.fresh / name).write_text(text)
