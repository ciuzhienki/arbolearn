"""Reconstruct dense edits and loss of winner certificates from the oracle stream."""

import hashlib
import re
import struct
from fractions import Fraction
from statistics import median

import schedule as s
from schedule import base as p
from schedule import require


def digest(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)


def counts(job, old, new, before, current):
    """Count edits and ranks that fell, independently of how the solver finds them."""
    n, w, feed = job.n, job.w, job.feed
    ones = int.from_bytes(b"\x01" * w, "little")
    changed = full = equal = one = three = 0
    prior_end = None
    for i in range(n):
        a, b = i * w, (i + 1) * w
        delta = int.from_bytes(old[a:b], "little") ^ int.from_bytes(new[a:b], "little")
        bits = (delta + 127 * ones) & (128 * ones)
        k = bits.bit_count()
        changed += k
        if feed == "cluster":
            if k:
                require(
                    prior_end in (None, a) and bits == 128 * (ones % (1 << (8 * k))),
                    "cluster gap",
                )
                prior_end = a + k
        elif feed == "several":
            require(
                k == (w + 7) // 8
                and all(
                    ((bits >> (8 * j)) & ((1 << 64) - 1)).bit_count() == 1
                    for j in range(0, w, 8)
                ),
                "unequal groups",
            )
        else:
            require(k == {"dense": w, "single": 1, "same": 0}[feed], "wrong edit count")
        if not k:
            equal += 1
        elif 2 * k >= w:
            full += 1
        else:
            offset = 20 * i
            oldbest, oldmode = struct.unpack_from("<H14xI", before, offset)
            newbest, newmode = struct.unpack_from("<H14xI", current, offset)
            one += newbest < oldbest
            three += newbest < oldbest or newmode < oldmode
    if feed == "cluster":
        require(changed == n, "wrong cluster length")
    return [changed, full, equal, one, three]


def project(job, raw):
    n, w = job.n, job.w
    m = n * w
    require(len(raw) == job.size and job == job.reference, "reference layout")
    data = memoryview(raw)
    require(
        max(data[:m]) <= 15 and 1 <= min(data[m : 2 * m]) and max(data[m : 2 * m]) <= 8,
        "bad plan",
    )
    book = hashlib.sha256(data[: 2 * m])
    first = book.copy()
    checks = []
    pos = 2 * m
    previous = before = None
    for _ in range(11):
        new = data[pos : pos + m]
        pos += m
        require(max(new) <= 15, "bad observation")
        current = data[pos : pos + 20 * n]
        pos += 20 * n
        book.update(new)
        first.update(new)
        first.update(b"".join(current[j : j + 2] for j in range(0, len(current), 20)))
        if previous is not None:
            checks.append(counts(job, previous, new, before, current))
        else:
            initial = book.hexdigest()
        previous, before = new, current
    require(pos == job.size, "trailing bytes")
    return {
        "initial": initial,
        "book": book.hexdigest(),
        "max": first.hexdigest(),
        "counts": checks,
    }


def work(job, evidence):
    n, w = job.n, job.w
    k, full, equal, one, three = evidence
    expected = {
        "single": (n, 0, 0),
        "same": (0, 0, n),
        "several": (n * ((w + 7) // 8), 0, 0),
        "dense": (n * w, n, 0),
        "cluster": (n, n // w + int(2 * (n % w) >= w), n - (n + w - 1) // w),
    }[job.feed]
    require(
        all(type(x) is int for x in evidence)
        and (k, full, equal) == expected
        and 0 <= one <= three <= n - full - equal,
        "invalid summary",
    )
    if job.method == "oracle":
        return [0] * 4
    if job.method in ("scan", "blocks"):
        return [0, 0, 0, n]
    if job.method == "rows":
        return [equal, 0, 0, n - equal]
    fail = three if job.contract == "three" else one
    return [equal, n - equal - full - fail, fail, full]


def proof(job, item, refs, previous):
    require(item["job"] == list(job) and digest(item["hash"]), "job or digest")
    reference = job == job.reference
    expected = {"process", "job", "raw", "hash", "audit_start", "audit"}
    require(
        set(item) == (expected | {"evidence"} if reference else expected),
        "record layout",
    )
    proc = item["process"]
    require(
        set(proc) == {"start", "end", "exit", "cpu", "rss", "stdout", "stderr"},
        "process layout",
    )
    require(
        all(
            type(v) is int and 0 <= v < 1 << 64
            for v in [
                item["audit_start"],
                item["audit"],
                *(proc[k] for k in ("start", "end", "exit", "rss", "cpu")),
            ]
        ),
        "invalid clocks",
    )
    duration = proc["end"] - proc["start"]
    require(
        0 < duration <= p.TIMEOUT * 10**9
        and proc["start"] >= previous
        and item["audit_start"] >= proc["end"]
        and item["audit"] > 0,
        "overlapping processes",
    )
    require(
        proc["exit"] == 0
        and 0 < proc["rss"] < p.RSS
        and proc["stderr"] == p.sha(b"")
        and proc["stdout"] == p.sha(item["raw"].encode("ascii")),
        "invalid worker exit, memory or output",
    )
    if reference:
        ref = item["evidence"]
        require(
            set(ref) == {"initial", "book", "max", "counts"}
            and all(digest(ref[t]) for t in ("book", "initial", "max"))
            and len(ref["counts"]) == 10,
            "invalid reference fields",
        )
        for other, entry in refs.items():
            if other[:3] == job[:3]:
                require(
                    entry["evidence"]["initial"] == ref["initial"],
                    "unpaired static input",
                )
                if other.feed == job.feed:
                    require(
                        entry["evidence"]["book"] == ref["book"],
                        "tasks received different observations",
                    )
        refs[job] = item
    original = refs[job.reference]
    ref = original["evidence"]
    require(
        item["hash"] == (ref["max"] if job.contract == "max" else original["hash"]),
        "oracle disagreement",
    )
    lines = item["raw"].splitlines()
    require(len(lines) == 12 and item["raw"].endswith("\n"), "missing requests")

    def numbers(i, label, count):
        kind, *tokens = lines[i].split("\t")
        require(
            kind == label
            and len(tokens) == count
            and all(
                re.fullmatch("0|[1-9][0-9]{0,19}", y) and int(y) < 1 << 64
                for y in tokens
            ),
            "malformed counters",
        )
        return list(map(int, tokens))

    timer, generate, validate, prep, storage, reply, encode = numbers(0, "setup", 7)
    kept = 4 * job.n if job.contract == "three" else 0
    if job.method in ("rows", "changes"):
        kept += job.n * job.w + job.reply
    require((storage, reply) == (0 if reference else kept, job.reply), "storage")
    calls = []
    for i, count in enumerate(ref["counts"]):
        tick, *call = numbers(i + 1, "call", 9)
        require(tick == i and call[4:] == work(job, count), "counter disagreement")
        calls.append(call)
    size, writing = numbers(-1, "file", 2)
    prefix = generate + validate + prep
    clock = prefix + encode + sum(sum(r[:4]) for r in calls) + writing
    require(0 < clock <= duration and size == job.size, "invalid elapsed time or size")
    dt = [r[2] for r in calls[3:]]
    mid = median(dt)
    return {
        "timer": timer,
        "steady": mid,
        "resolved": int(mid >= 20 * timer > 0 and min(dt) > 0),
        "validated": median(r[1] + r[2] for r in calls[3:]),
        "first_service": calls[0][2],
        "second_service": calls[1][2],
        "third_service": calls[2][2],
        "first": prefix + sum(calls[0][:3]),
        "setup": prefix,
        "ten": prefix + sum(sum(c[:3]) for c in calls),
        "ten_checked": validate + prep + sum(c[1] + c[2] for c in calls),
        "initial_generation": generate,
        "initial_validation": validate,
        "prepare": prep,
        "outside": duration - clock,
        "validation_total": sum(c[1] for c in calls),
        "generation_total": sum(c[0] for c in calls),
        "service_total": sum(c[2] for c in calls),
        "encoding": encode + sum(c[3] for c in calls) + writing,
        "storage": storage,
        "reply": reply,
        "staged": size,
        "process": duration,
        "cpu": proc["cpu"],
        "rss": proc["rss"],
        "audit": item["audit"],
        **dict(
            zip(
                ("same", "patch", "lost", "full"),
                map(sum, zip(*(c[4:] for c in calls), strict=True)),
                strict=True,
            )
        ),
    }


def paired(rows):
    for job, item in rows.items():
        if job.method != "changes":
            continue
        others = [(m, rows[job._replace(method=m)]) for m in s.METHODS[:3]]
        # Python keeps the first minimum in the registered Scan, Blocks, Rows order.
        name, baseline = min(others, key=lambda x: x[1]["steady"])
        ok = item["resolved"] and baseline["resolved"]
        yield job, name, Fraction(item["steady"], baseline["steady"]) if ok else None


def verdict(rows, contract):
    primary = [
        (j.feed, ratio)
        for j, _, ratio in paired(rows)
        if j.contract == contract and j.feed in ("single", "dense")
    ]
    require(len(primary) == 12, "incomplete stage")
    for feed, ratio in primary:
        if ratio is not None and ratio > (
            Fraction(17, 20) if feed == "single" else Fraction(5, 4)
        ):
            return "fail"
    if any(r is None for _, r in primary):
        return "unresolved"
    return "pass"
