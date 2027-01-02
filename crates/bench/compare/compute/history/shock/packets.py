"""Restore every design from an archived task stream and cross-check Adam independently."""

import gzip
import hashlib
import math
import resource
import struct
import subprocess
from dataclasses import dataclass, field
from time import perf_counter_ns

from outcomes import (
    DATES,
    ROWS,
    STATES,
    best,
    decode,
    demand,
    draw,
    empirical,
    ordering,
    reproduce,
    require,
    scalar,
    solve,
    stamp,
    table,
)


@dataclass
class Schedule:
    draw: dict = field(default_factory=dict)
    clocks: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)
    charge: dict = field(default_factory=dict)


def once(task, tape, seed, arms, codes):
    env = table(task)
    for code in codes:
        loss, period, rate = decode(code)
        first, second, total = ([0.0] * 227 for _ in range(3))
        m = scalar.initialize(seed)
        peak = 0.0
        comparisons = 0
        for step in range(1, DATES[-1] + 1):
            h, q = zip(*(scalar.predict(m, s) for s in STATES))
            if (step - 1) % period == 0:
                saved = q
            bootstrap = [
                0.95 * base[row.index(max(row))]
                for base, row in zip(saved, q, strict=True)
            ]
            g = [0.0] * 227
            for i in STATES:
                errors = []
                for a in range(3):
                    idx = 3 * i + a
                    d = demand(i % 2, tape[ROWS * (step - 1) + idx])
                    reward, j = env[idx][d]
                    y = reward + (bootstrap[j] if j is not None else 0.0)
                    v = q[i][a] - y
                    errors.append(v if loss == "square" else min(1.0, max(-1.0, v)))
                scalar.grad(m, i, h[i], errors, g)
            scalar.update_adam(m, [v / ROWS for v in g], first, second, step, rate)
            total = [x + y for x, y in zip(total, m, strict=True)]
            if step in DATES:
                for label, params in [("L", m), ("M", [x / step for x in total])]:
                    actual = arms.values[step, code, label]
                    check = [x for s in STATES for x in scalar.predict(params, s)[1]]
                    peak = max(
                        peak,
                        max(
                            scalar.gap(x, y) for x, y in zip(actual, check, strict=True)
                        ),
                    )
                    require(
                        peak <= 1e-7
                        and all(best(actual, s) == best(check, s) for s in STATES),
                        "Adam witness",
                    )
                    comparisons += 32
        yield code, step, comparisons, peak


def read(lines, panel, task, index, stream, spec, fingerprint, stats):
    def get(*args):
        words = next(lines)
        require(words[: len(args)] == list(map(str, args)), str(args))
        return words[len(args) :]

    def scores(token):
        raw = bytes.fromhex(token)
        fingerprint.update(raw)
        q = struct.unpack(">96d", raw)
        require(all(map(math.isfinite, q)), "nonfinite forecast")
        return q

    seed, key, _ = stream
    anchor = index % 3
    (init,) = map(int, get("T", seed, key, anchor))
    require(init >= 0, "initialization time")
    tapes = reproduce(key, anchor)
    tables = {}
    result = {}
    for arm, codes in spec.items():
        require(not get("A", arm), "arm")
        tape = tapes[arm]
        fingerprint.update(tape)
        rec = result[arm] = Schedule()
        last = (0, 0)
        for stop in DATES:
            clock, sim, tag = map(int, get("V", stop))
            require(clock > last[0] and sim > last[1], "sampling time")
            rec.draw[stop] = last = (clock, sim)
            prefix = tape[: stop * ROWS]
            require(tag == stamp(prefix), "ticket order")
            tables[arm, stop] = empirical(prefix)
        previous = 0
        for stop in DATES:
            count, solve_ns, query, values = get("P", stop)
            count, solve_ns, query = map(int, [count, solve_ns, query])
            require(count > previous and min(solve_ns, query) >= 0, "planner time")
            previous = count
            q = scores(values)
            expected = solve(task, tables[arm, stop])[1]
            require(
                max(abs(x - y) for x, y in zip(q, expected, strict=True)) < 1e-12,
                "planner",
            )
            rec.values[stop, None, "P"] = q
            rec.charge[stop, None, "P"] = (0, count, 0, solve_ns, query)
        for code in codes:
            (prep,) = map(int, get("M", code))
            require(prep >= 0, "state init")
            last = (0, 0)
            for stop in DATES:
                update, mean = map(int, get("C", stop))
                require(update > last[0] and mean > last[1], "training time")
                rec.clocks[stop, code] = (prep + update, mean)
                last = (update, mean)
                for label in "LM":
                    export, query, values = get("Q", stop, label)
                    export, query = int(export), int(query)
                    require(
                        export >= 0 and (label == "M" or export == 0) and query > 0,
                        "readout time",
                    )
                    rec.values[stop, code, label] = scores(values)
                    rec.charge[stop, code, label] = (
                        init + prep,
                        update,
                        mean if label == "M" else 0,
                        export,
                        query,
                    )
        if index == 0 and panel == "screen":
            for witness in once(task, tape, seed, rec, codes):
                stats["witness"].append((task, arm, *witness))
    for arm, control in ("CS", "BF"):
        for stop in DATES:
            require(tables[arm, stop] == tables[control, stop], "different counts")
            k = (stop, None, "P")
            require(
                result[arm].values[k] == result[control].values[k],
                "different empirical plans",
            )
    return init, result


def request(task, keys, specs):
    def line(i):
        seed, key, _ = keys[i]
        cells = " ".join(
            f"{arm}:" + ",".join(map(str, codes)) for arm, codes in specs[i].items()
        )
        return f"{task} {seed} {key} {i % 3} {cells}\n"

    return "".join(line(i) for i in range(len(keys))).encode("ascii")


def child():
    x = resource.getrusage(resource.RUSAGE_CHILDREN)
    return x.ru_utime + x.ru_stime, x.ru_maxrss


def charge(records, arm):
    totals = [0] * 8
    for _, rows in records:
        model = rows[arm]
        codes = [code for t, code in model.clocks if t == 256]
        count, solve_ns, query = 0, 0, 0
        for t in DATES:
            _, count, _, e, q = model.charge[t, None, "P"]
            solve_ns += e
            query += q
        init_update, means = map(sum, zip(*(model.clocks[256, c] for c in codes)))
        inference = sum(
            e + q
            for (_, code, _), (_, _, _, e, q) in model.charge.items()
            if code is not None
        )
        values = [
            *model.draw[256],
            count + solve_ns + query,
            len(codes),
            len(codes) * 256,
            init_update,
            means,
            inference,
        ]
        totals = [x + y for x, y in zip(totals, values, strict=True)]
    return totals


def collect(panel, task, keys, picks, worker, folder, stats):
    specs = [ordering(i, picks) for i in range(len(keys))]
    commands = request(task, keys, specs)
    path = folder / f"{panel}-{task}.txt.gz"
    if worker:
        cpu0 = child()[0]
        start = perf_counter_ns()
        job = subprocess.run(
            [str(worker)], input=commands, stdout=subprocess.PIPE, check=True
        )
        elapsed = perf_counter_ns() - start
        cpu, peak = child()
        with path.open("xb") as f:
            f.write(gzip.compress(job.stdout, compresslevel=2, mtime=0))
        del job
    data = gzip.decompress(path.read_bytes())
    lines = iter(line.split() for line in data.decode("ascii").splitlines())
    sha = hashlib.sha256(commands)
    begin = perf_counter_ns()
    records = [
        read(lines, panel, task, i, k, specs[i], sha, stats) for i, k in enumerate(keys)
    ]
    require(next(lines, None) is None, "trailing data")
    audit = perf_counter_ns() - begin
    begin = perf_counter_ns()
    labels = []
    if panel == "development":
        for _, _, key in keys:
            tape = bytes(int(128 * draw(key, j)) for j in range(ROWS * 64))
            sha.update(tape)
            labels.append(empirical(tape))
    label_ns = perf_counter_ns() - begin if labels else 0
    initial = sum(c for c, _ in records)
    billed = initial
    for arm in sorted(specs[0]):
        x = charge(records, arm)
        billed += sum(x[:3]) + sum(x[5:])
        stats["ledger"].append((panel, task, arm, len(keys) * ROWS * 256, *x))
    costs = (elapsed, cpu - cpu0, peak, label_ns, audit) if worker else ()
    return (
        [r for _, r in records],
        labels,
        costs,
        (initial, billed),
        f"{sha.hexdigest()}  {panel}-{task}\n",
    )
