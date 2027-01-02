"""Fresh one-shot comparison. Inputs contain only task and greedy actions."""

import csv
import math
import random
import time

import accept
import support

COUNT = 64 * 4 * 3
DENOM = 20**256
WEIGHTS = tuple(19**i * 20 ** (255 - i) for i in range(256))
GRID = 1 << 32
NUM = (1, 2, 4, 8, 16, 32, 56)


def seed(case, phase, trial):
    return (0xACCE2027 << 32) | (case << 16) | (phase << 12) | trial


def tapes(case, stage, n):
    for i in range(n):
        draw = random.Random(seed(case, stage, i)).random
        yield [draw() for _ in range(256)]


def nominate(case, task, policies):
    start, low, high = accept.SUPPORT[task]
    sums = dict.fromkeys(accept.OLD, 0.0)
    cost = 0
    for tape in tapes(case, 0, 32):
        for k in accept.OLD:
            r, n = accept.rollout(task, policies[k], tape, start)
            assert low <= r <= high
            sums[k] += r
            cost += n
    return max(sums, key=lambda k: (sums[k], k)), cost


def pair_ticks(task, a, b, tape):
    x = y = accept.SUPPORT[task][0]
    diff = used = shared = 0
    split = False
    for u, w in zip(tape, WEIGHTS, strict=True):
        if x not in a and y not in b:
            break
        if not split and a[x] == b[y]:
            x, _ = accept.step(task, x, a[x], u)
            y = x
            used += 1
            shared += 1
            continue
        split = True
        rx = ry = 0
        if x in a:
            x, rx = accept.step(task, x, a[x], u)
            used += 1
        if y in b:
            y, ry = accept.step(task, y, b[y], u)
            used += 1
        diff += w * (round(20 * rx) - round(20 * ry))
    return diff, used, shared, int(split)


def promote(diffs, loss):
    assert all(d >= -loss for d in diffs)
    if loss <= 0:
        return any(d > 0 for d in diffs)
    # Directed rounding preserves the one-sided error guarantee.
    width = -((-loss * GRID) // DENOM)
    lower = [d * GRID // DENOM for d in diffs]
    scale = 64 * width
    numerator = sum(math.prod(scale + f * d for d in lower) for f in NUM)
    return numerator >= 20 * len(NUM) * scale ** len(lower)


def validate(row):
    case, task = int(row["case"]), row["task"]
    t = time.process_time_ns()
    policies = {n: accept.policy(task, row[f"policy_{n}"]) for n in (*accept.OLD, 512)}
    offer, discovery = nominate(case, task, policies)
    a, b = policies[offer], policies[512]
    _, lo, hi = accept.SUPPORT[task]
    full = int(hi - lo) * DENOM
    start = time.process_time_ns()
    loss, calls, edges = support.integer_bound(task, a, b) if a != b else (0, 0, 0)
    assert loss <= full
    certified = time.process_time_ns()
    pairs, steps, saved, forks = [], 0, 0, 0
    if a != b:
        for tape in tapes(case, 1, 128):
            d, n, p, f = pair_ticks(task, a, b, tape)
            pairs.append(d)
            steps += n
            saved += p
            forks += f
    done = time.process_time_ns()
    ordinary = promote(pairs, full)
    proposed = promote(pairs, loss)
    floating = accept.log_evidence([x / DENOM for x in pairs], hi - lo) >= math.log(20)
    decision = {
        "case": case,
        "task": task,
        "offer": offer,
        "ordinary": offer if ordinary else 512,
        "proposed": offer if proposed else 512,
        "float_disagreement": int(ordinary != floating),
        "mean_delta": sum(pairs) / (len(pairs) * DENOM) if pairs else 0.0,
        "max_loss": loss / DENOM,
        "pairs": len(pairs),
        "discovery": discovery,
        "confirmation": steps,
        "saved": saved,
        "forks": forks,
        "support_calls": calls,
        "edge_visits": edges,
    }
    times = {
        "case": case,
        "discovery_ns": start - t,
        "support_ns": certified - start,
        "rollouts_ns": done - certified,
        "decisions_ns": time.process_time_ns() - done,
    }
    return decision, times


def write(name, rows):
    with open("new-" + name + ".csv", "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    with open("new-policies.csv") as f:
        data = csv.DictReader(f)
        assert data.fieldnames == accept.FIELDS
        rows = list(data)
    assert [int(r["case"]) for r in rows] == list(range(COUNT))
    decisions, timings = [], []
    for row in rows:
        d, t = validate(row)
        decisions.append(d)
        timings.append(t)
    write("choices", decisions)
    write("timing", timings)
