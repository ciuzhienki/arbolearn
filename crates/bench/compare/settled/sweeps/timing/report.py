"""Summarize paired recommendation timings. Optionally collect fresh Rust records first."""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

TASKS = ("cart", "pendulum8", "pendulum48", "binary-safe", "tie")
CELLS = [(task, batch) for task in TASKS for batch in (1, 32)]
SEEDS = [s for start in (28_493_000, 28_494_000) for s in range(start, start + 32)]
HEADERS = {
    "work": "task,seed,visits,full_steps,paid,steps",
    "pairs": "task,batch,index,bounded_first,passes,ordinary_ns,bounded_ns",
    "latency": "task,batch,calls,p50_ns,p95_ns,bounded_p50_ns,bounded_p95_ns",
}


def pack(folder, raw):
    """Keep one work record after verifying that both batch sizes match."""
    folder.mkdir(exist_ok=True)
    audit = {}
    rows = {"pairs": [], "latency": []}
    for case, size in CELLS:
        with (raw / f"{case}-{size}.csv").open() as f:
            data = list(csv.reader(f, strict=True))
        assert len(data) == 89
        for i, (kind, task, batch, *fields) in enumerate(data):
            assert task == case and int(batch) == size
            if i < 64:
                assert kind == "audit" and int(fields[0]) == SEEDS[i]
                assert fields == audit.setdefault((case, i), fields)
            elif i < 88:
                assert kind == "pair"
                rows["pairs"].append([task, batch, *fields])
            else:
                assert kind == "latency"
                rows["latency"].append([task, batch, *fields])
    rows["work"] = [[task, *values] for (task, _), values in sorted(audit.items())]
    for name, items in rows.items():
        with (folder / f"{name}.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADERS[name].split(","))
            writer.writerows(items)


def read(folder, name):
    with (folder / f"{name}.csv").open() as f:
        data = csv.reader(f, strict=True)
        assert ",".join(next(data)) == HEADERS[name]
        for task, *fields in data:
            assert task in TASKS
            yield task, tuple(map(int, fields))


def report(folder):
    work = defaultdict(list)
    blocks = defaultdict(list)
    queries = {}
    for task, (seed, visits, full, paid, steps) in read(folder, "work"):
        assert seed == SEEDS[len(work[task])]
        assert visits == (192 if task == "pendulum48" else 128)
        assert 0 < paid <= visits <= full and paid <= steps <= full
        if task == "tie":
            assert visits == full == paid == steps
        work[task].append((visits, full, paid, steps))
    for task, (batch, *pair) in read(folder, "pairs"):
        blocks[task, batch].append(pair)
    for task, (batch, *times) in read(folder, "latency"):
        assert (task, batch) not in queries
        queries[task, batch] = times
    assert set(CELLS) == set(blocks) == set(queries)
    print(
        "task,batch,calls,visits,paid,full_steps,steps,saved,q1,median,q3,first_ab,first_ba,second_ab,second_ba,query_p50_us,query_p95_us,bounded_p50_us,bounded_p95_us,roots_s,bounded_roots_s,pair_wins,gate"
    )
    out = csv.writer(sys.stdout, lineterminator="\n")
    for task, batch in CELLS:
        assert len(work[task]) == 64 and len(blocks[task, batch]) == 24
        visits, full, paid, steps = map(sum, zip(*work[task]))
        calls, p50, p95, b50, b95 = queries[task, batch]
        assert 0 < p50 <= p95 and 0 < b50 <= b95
        ratios = []
        per = [[], [], [], []]
        plain, guarded = 0, 0
        for i, (index, reverse, passes, a, b) in enumerate(blocks[task, batch]):
            assert index == i and reverse == (i % 4 in (1, 2))
            assert 1 <= passes <= 256 and calls * batch == 24 * 32 * passes
            assert a > 0 and b > 0
            plain += a
            guarded += b
            ratios.append(a / b)
            per[2 * (i % 2) + reverse].append(a / b)
        order = list(map(statistics.median, per))
        q1, median, q3 = statistics.quantiles(ratios, n=4, method="inclusive")
        gate = "slower" if max(order) < 1 else "mixed"
        if min(order) > 1:
            gate = "pass" if b95 <= p95 else "tail"
        out.writerow(
            [
                task,
                batch,
                calls,
                visits,
                paid,
                full,
                steps,
                f"{1 - steps / full:.6f}",
                *[f"{x:.4f}" for x in (q1, median, q3, *order)],
                *[f"{x / 1000:.3f}" for x in (p50, p95, b50, b95)],
                *[f"{calls * batch * 1e9 / x:.2f}" for x in (plain, guarded)],
                sum(x > 1 for x in ratios),
                gate,
            ]
        )


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if len(sys.argv) > 2:
        pack(directory, Path(sys.argv[2]))
    report(directory)
