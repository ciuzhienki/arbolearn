"""Independent replay from the commitment and high-precision reconstruction."""

import hashlib
import json
import lzma
import math
import sys
import time
from decimal import Decimal as D
from decimal import localcontext
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
DISCOUNT = D("0.95")
TIE = D("1e-10")
METHODS = ("Local", "Quadratic", "Pooled", "FQI", "LSPI")
ZERO = D(0)
ONE = D(1)


def require(ok, context):
    if not ok:
        raise ValueError(context)


def verify_manifest(path, base):
    for line in path.read_text().splitlines():
        sha, name = line.split()
        with (base / name).open("rb") as src:
            require(hashlib.file_digest(src, "sha256").hexdigest() == sha, name)


def draw(prefix, role):
    stream = hashlib.shake_256(f"{prefix}/{role}".encode())
    data = stream.digest(8192)
    offset = 0

    def take(n):
        nonlocal data, offset
        while True:
            if offset == len(data):
                data = stream.digest(len(data) * 2)
            x = int.from_bytes(data[offset : offset + 8], "little")
            offset += 8
            if x - x % n + n <= 1 << 64:
                return x % n

    return take


def shuffle(take, n):
    bag = list(range(n))
    result = []
    for _ in range(n - 1):
        pick = take(len(bag))
        result.append(bag[pick])
        bag[pick] = bag[-1]
        bag.pop()
    return bag + result[::-1]


def model(task, j, i, a):
    t, s = divmod(i % 6, 2)
    if task == "throughput":
        top = (60 + 30 * s) * 8**a
        bottom = 100 * (8 + j) ** a
        high = (0, 16, 26)[a] + 20 * s
        low = high - 25 * (1 + t)
    else:
        base = 100 * (64 + 2 * j * j)
        bottom = base * 5**a
        top = bottom - (base - 64 * (50 + 35 * s)) * 3**a
        low = -18 * a
        high = 100 + low
    g = math.gcd(top, bottom)
    return top // g, bottom // g, low, high


def counts_from_scratch(history):
    result = [[[0] * 3 for _ in range(3)] for _ in range(30)]
    for start in range(0, len(history), 91):
        for i, actions in enumerate(result):
            j = start + 3 * i
            a, reward, next_idx = history[j : j + 3]
            cell = actions[a]
            cell[0] += 1
            cell[1] += reward if reward < 128 else reward - 256
            cell[2] += int(next_idx != 255 and next_idx % 2 == 1)
    return result


def replay(root, tape, number=32):
    pos = 0
    for task in ("recovery", "throughput"):
        for case in range(number):
            prefix = f"lspi/1/{root}/{task}/{case}"
            anchors = ([0, 1, 2, 6, 8], [0, 2, 6, 7, 8])[draw(prefix, "layout")(2)]
            stops = draw(prefix, "stop")
            early, late = 252 + stops(84), 504 + stops(168)
            mask = draw(prefix, "mask")
            streams = {}
            for h in range(6):
                slots = shuffle(mask, 5)
                arms = shuffle(mask, 3)
                for k in range(5):
                    for u in range(2):
                        i = k * 6 + h
                        a = arms[(slots.index(k) + u) % 3]
                        n, d, neg, pos_pay = model(task, anchors[k], i, a)
                        rand = draw(prefix, f"draw/{i}/{a}")
                        seq = []
                        for _ in range(late if u == 0 else late // 2):
                            y = int(rand(d) < n)
                            seq.append(
                                bytes(
                                    (
                                        a,
                                        (pos_pay if y else neg) & 255,
                                        (i // 2 + 1) * 2 + y if h < 4 else 255,
                                    )
                                )
                            )
                        streams[i, u] = seq
            for visible in (1, 2):
                require(tape[pos : pos + 5] == bytes(anchors), "anchors")
                pos += 5
                start = pos
                for sweep in range(late):
                    m, u = divmod(sweep, visible)
                    row = b"".join(streams[i, u][m] for i in range(30))
                    require(tape[pos : pos + 90] == row, "observation")
                    pos += 90
                    mark = 1 if sweep == early - 1 else 2 if sweep == late - 1 else 0
                    require(tape[pos] == mark, "stop marker")
                    pos += 1
                    if mark:
                        label = {
                            "task": task,
                            "history": case,
                            "anchors": anchors,
                            "visible": visible,
                            "stop": "early" if mark == 1 else "late",
                            "sweeps": sweep + 1,
                        }
                        yield label, counts_from_scratch(tape[start:pos])
    require(pos == len(tape), "trailing bytes")


def feature(j, i):
    t, s = divmod(i % 6, 2)
    x = D(j) / 4 - 1
    sign = D(2 * s - 1)
    return [ONE, x, sign, D(t - 1), x * sign, x * (t - 1)]


def exact_rank(rows):
    # All entries are multiples of 1/4. Eliminate over the integers.
    work = [[int(4 * v) for v in row] for row in rows]
    rank = 0
    for j in range(6):
        if not work:
            break
        pivot = max(work, key=lambda row: abs(row[j]))
        if pivot[j] == 0:
            continue
        work.remove(pivot)
        work = [
            [pivot[j] * v - row[j] * x for x, v in zip(pivot, row, strict=True)]
            for row in work
        ]
        rank += 1
    return rank


def infinity(a):
    return max(sum(map(abs, row)) for row in a)


def inverse(a):
    # Independent high-precision Gauss-Jordan reduction.
    n = len(a)
    scale = infinity(a)
    rows = [list(row) + [D(j == i) for j in range(n)] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(rows[k][i]))
        rows[p], rows[i] = rows[i], rows[p]
        den = rows[i][i]
        if abs(den) <= scale * D("1e-12"):
            return None, "pivot"
        rows[i] = [v / den for v in rows[i]]
        for k, row in enumerate(rows):
            if k != i and row[i]:
                rows[k] = [x - row[i] * y for x, y in zip(row, rows[i], strict=True)]
    inv = [row[n:] for row in rows]
    condition = scale * infinity(inv)
    return (None, "condition") if condition > D("1e10") else (inv, condition)


def multiply(a, x):
    return [sum(y * z for y, z in zip(row, x, strict=True)) for row in a]


def decision(q):
    return [next(a for a, v in enumerate(row) if max(row) - v <= TIE) for row in q]


def close(actual, expected, tolerance=D("1e-8")):
    if isinstance(expected, list):
        return all(
            close(x, y, tolerance) for x, y in zip(actual, expected, strict=True)
        )
    return abs(D(actual) - expected) <= tolerance


def plans(anchors, counts):
    local = [[ZERO] * 3 for _ in range(30)]
    pooled = [[ZERO] * 3 for _ in range(30)]
    q2 = [[ZERO] * 3 for _ in range(30)]
    # Fit in raw anchor units, independently of the worker's centered coordinates.
    basis = [[D(1), D(x), D(x * x)] for x in anchors]
    inverse_gram, _ = inverse(
        [[sum(z[u] * z[v] for z in basis) for v in range(3)] for u in range(3)]
    )
    for t in (2, 1, 0):
        for s in range(2):
            nodes = [k * 6 + t * 2 + s for k in range(5)]
            for a in range(3):
                donors = {
                    x: counts[i][a]
                    for x, i in zip(anchors, nodes, strict=True)
                    if counts[i][a][0]
                }

                def backup(i, q, r, p, t=t, s=s):
                    if t == 2:
                        return r
                    j = i - s + 2
                    return r + DISCOUNT * (p * max(q[j + 1]) + (1 - p) * max(q[j]))

                n, total, good = map(sum, zip(*donors.values(), strict=True))
                for x, i in zip(anchors, nodes, strict=True):
                    pooled[i][a] = backup(i, pooled, D(total) / (100 * n), D(good) / n)
                    lo = max((y for y in donors if y <= x), default=min(donors))
                    hi = min((y for y in donors if y >= x), default=max(donors))
                    weights = (
                        {lo: ONE}
                        if lo == hi
                        else {lo: D(hi - x) / (hi - lo), hi: D(x - lo) / (hi - lo)}
                    )
                    r, p = [
                        sum(f * donors[y][c] / donors[y][0] for y, f in weights.items())
                        for c in [1, 2]
                    ]
                    local[i][a] = backup(i, local, r / 100, p)
                rhs = multiply(
                    list(zip(*basis, strict=True)), [local[i][a] for i in nodes]
                )
                pred = multiply(basis, multiply(inverse_gram, rhs))
                for i, value in zip(nodes, pred, strict=True):
                    q2[i][a] = value
    return {"Local": local, "Quadratic": q2, "Pooled": pooled}


def check_linear(z, counts, fit, lspi):
    # Reassemble from the observed rows for each policy. No successor sketch.
    q = [[ZERO] * 3 for _ in range(30)]
    visited = [[0] * 30]
    status = "limit" if lspi else "ok"
    fitted = 0
    for step in range(8):
        a = [[D(u == v) for v in range(18)] for u in range(18)]
        b = [ZERO] * 18
        for i, arms in enumerate(counts):
            for arm, (n, pay, good) in enumerate(arms):
                if n == 0:
                    continue
                responses = D(pay) / 100
                offsets = [(arm * 6, n, z[i])]
                if i % 6 < 4:
                    for y, count in enumerate((n - good, good)):
                        j = (i // 2 + 1) * 2 + y
                        if lspi:
                            offsets.append(
                                (visited[-1][j] * 6, -DISCOUNT * count, z[j])
                            )
                        else:
                            responses += DISCOUNT * count * max(q[j])
                for u, k in enumerate(z[i], start=arm * 6):
                    b[u] += k * responses
                    for base, factor, vector in offsets:
                        for v, x in enumerate(vector, start=base):
                            a[u][v] += k * factor * x
        if step == 0 or lspi:
            inv, cond = inverse(a)
        if inv is None:
            status = cond
            break
        w = multiply(inv, b)
        observed = fit["weights"][step]
        require(close(observed, w), "coefficient mismatch")
        q = list(
            map(
                list,
                zip(
                    *(multiply(z, w[start : start + 6]) for start in (0, 6, 12)),
                    strict=True,
                ),
            )
        )
        for arm in range(3):
            reported = list(map(D, observed[6 * arm : 6 * arm + 6]))
            require(
                close(multiply(z, reported), [v[arm] for v in q]),
                "intermediate predictions",
            )
        estimate, residual = fit["checks"][step]
        require(0 <= residual <= 1e-11 and 0 < estimate <= 1e10, "numerical gate")
        require(abs(cond - D(estimate)) <= D("1e-7") * cond, "condition mismatch")
        what = list(map(D, observed))
        error = max(abs(x - y) for x, y in zip(multiply(a, what), b, strict=True))
        divisor = infinity(a) * max(map(abs, what)) + max(map(abs, b))
        require(error <= D("1e-11") * divisor, "reconstructed residual")
        nxt = decision(q)
        require(nxt == fit["moves"][step], "greedy trace")
        fitted += 1
        if lspi and nxt in visited:
            status = "ok" if nxt == visited[-1] else "cycle"
            break
        visited.append(nxt)
    require(
        all(len(fit[k]) == fitted for k in ("weights", "checks", "moves")),
        "trace length",
    )
    require(fit["status"] == status, "fit status")
    return q


def oracle(label):
    task = label["task"]

    def outcome(i, a):
        n, d, r0, r1 = model(task, label["anchors"][i // 6], i, a)
        return [(D(d - n) / d, D(r0) / 100), (D(n) / d, D(r1) / 100)]

    @cache
    def score(i, a):
        return sum(
            p
            * (
                r
                + (
                    ZERO
                    if i % 6 >= 4
                    else DISCOUNT
                    * max(score(2 * (i // 2 + 1) + y, h) for h in range(3))
                )
            )
            for y, (p, r) in enumerate(outcome(i, a))
        )

    opt = [[score(i, a) for a in range(3)] for i in range(30)]

    def forward(policy):
        value = ZERO
        mass = [ONE / 30] * 30
        for i, a in enumerate(policy):
            for y, (p, r) in enumerate(outcome(i, a)):
                value += mass[i] * p * r
                if i % 6 < 4:
                    mass[2 * (i // 2 + 1) + y] += DISCOUNT * mass[i] * p
        return value

    return opt, forward


def check(label, counts, worker, report):
    require(
        worker["sweeps"] == label["sweeps"] and counts == worker["counts"],
        "prefix counts",
    )
    require(
        set(report) == set(label) | {"scores", "optimal"}
        and all(report[k] == v for k, v in label.items()),
        "labels",
    )
    require(
        tuple(worker["fits"]) == METHODS and tuple(report["scores"]) == METHODS,
        "methods",
    )
    require(
        all(
            isinstance(worker[k], int) and worker[k] > 0
            for k in ("count_ns", "linear_ns")
        ),
        "timing",
    )
    z = [feature(label["anchors"][i // 6], i) for i in range(30)]
    rank = sum(
        exact_rank([f for f, row in zip(z, counts, strict=True) if row[a][0]])
        for a in range(3)
    )
    require(rank <= 18 and (label["visible"] != 2 or rank == 18), "design rank")
    tabular = plans(label["anchors"], counts)
    opt, forward = oracle(label)
    best = sum(max(q) for q in opt) / 30
    require(close(report["optimal"], best, TIE), "optimal return")
    for method, fit in worker["fits"].items():
        require(isinstance(fit["ns"], int) and fit["ns"] > 0, "readout time")
        if method in tabular:
            require(
                fit["status"] == "ok"
                and not any(fit[k] for k in ("weights", "checks", "moves")),
                "planner",
            )
            q = tabular[method]
        else:
            q = check_linear(z, counts, fit, method == "LSPI")
        policy = decision(q)
        require(close(fit["q"], q) and fit["policy"] == policy, "final predictions")
        score = report["scores"][method]
        if fit["status"] != "ok":
            require(score is None, "failed fit was scored")
            continue
        value = forward(policy)
        require(
            close(score["return"], value, TIE)
            and close(score["regret"], best - value, TIE),
            "policy return",
        )
        require(
            score["suboptimal"]
            == sum(max(opt[i]) - opt[i][a] > TIE for i, a in enumerate(policy)),
            "suboptimal",
        )
        require(
            score["unsupported"]
            == sum(counts[i][a][0] == 0 for i, a in enumerate(policy)),
            "unsupported",
        )
    return rank


def audit(directory):
    require(__debug__, "run without -O")
    started = time.perf_counter_ns()
    verify_manifest(HERE / "lock.sha256", HERE)
    for name in ["protocol", "source"]:
        verify_manifest(HERE / f"{name}.sha256", HERE)
    verify_manifest(HERE / "commitment.sha256", directory)
    meta = json.loads((directory / "metadata.json").read_text())
    require(
        meta["lock"] == hashlib.sha256((HERE / "lock.sha256").read_bytes()).hexdigest(),
        "implementation lock",
    )
    root = (directory / "seeds.tsv").read_text().strip()
    tape = lzma.decompress((directory / "tape.bin.xz").read_bytes())
    ranks = []
    with (
        localcontext() as ctx,
        lzma.open(directory / "worker.jsonl.xz", "rt") as workers,
        lzma.open(directory / "scores.jsonl.xz", "rt") as scores,
    ):
        ctx.prec = 44
        rows = zip(replay(root, tape), workers, scores, strict=True)
        for index, ((label, counts), w, s) in enumerate(rows):
            worker = json.loads(w)
            require(worker["index"] == index, "index")
            ranks.append(check(label, counts, worker, json.loads(s)))
    require(len(ranks) == 256, "cardinality")
    verification = {"ranks": ranks, "review_ns": time.perf_counter_ns() - started}
    audit_path = directory / "audit.json"
    if audit_path.exists():
        require(json.loads(audit_path.read_text())["ranks"] == ranks, "recorded ranks")
    else:
        with audit_path.open("x") as target:
            target.write(json.dumps(verification, sort_keys=True) + "\n")
    print(
        f"Verified {len(ranks)} readouts and {len(ranks) * 5} fits in {verification['review_ns'] / 1e9:.3f}s."
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
