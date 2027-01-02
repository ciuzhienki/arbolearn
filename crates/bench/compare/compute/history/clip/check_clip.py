"""Check masks, responses, publication timing and paired first differences."""

import collections
import struct

from collect import (
    ARMS,
    DEV,
    EPS,
    GRADE,
    MASK,
    STOPS,
    actions,
    arm,
    require,
    state,
    unpack,
)


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def single(x):
    return unpack(bits(x))


def bellman(r, q):
    return single(r + single(single(0.95) * q))


def draw(seed, j):
    z = state(seed, j)
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return ((z ^ (z >> 31)) >> 11) / 2**53


def tape(req, out):
    pay, _, choice = req["seeds"]
    mask = sum(1 << (2 * i + int(draw(choice, i) >= 0.5)) for i in range(8))
    require(mask == out["mask"] and len(out["payments"]) == 192, "coverage mask")
    for k, payment in enumerate(out["payments"]):
        expected = 0
        for j in range(32):
            if (j % 2 or (mask >> (j // 2)) & 1) and draw(pay, 32 * k + j) < GRADE[
                j // 2
            ]:
                expected |= 1 << j
        require(payment == expected, "reward stream")


def verify(req, out, timer):
    tape(req, out)
    h = req["period"]
    offset = req["rotation"]
    arms = ARMS if h else DEV
    order = list(arms[offset:] + arms[:offset])
    require(
        timer["generation"] > 0 and set(out) == {"arms", "payments", "mask"},
        "worker fields",
    )
    require(
        order == [a["arm"] for a in out["arms"]] == [c["arm"] for c in timer["arms"]],
        "rotation",
    )
    for a, c in zip(out["arms"], timer["arms"], strict=True):
        name = a["arm"]
        period = (100 if name == "D" else h) if h else int(name[1:])
        host = name in ("W", "S", "C")
        require(
            a["h"] == period
            and len(a["losses"]) == 192
            and all(unpack(u) >= 0 for u in a["losses"]),
            "period or loss",
        )
        require(len(a["labels"]) == (192 - h if host else 0), "labels")
        require(len(a["probes"]) == (192 - h if name == "C" else 0), "probe length")
        require(len(a["limits"]) == (192 if name == "C" else 0), "bounds")
        require(
            len(a["picks"]) == (192 if name in ("C", "W") else 0)
            and all(0 <= v < 65536 for v in a["picks"]),
            "action mask",
        )
        for k, w, t in zip(STOPS, a["windows"], c["windows"], strict=True):
            require(
                (w["step"], w["copies"], w["reads"], w["writes"])
                == (k, k // period, (k - h) * host, k * host),
                "update counts",
            )
            require(
                all(t[j] > 0 for j in ("setup", "train", "diagnostic", "inference")),
                "cost record",
            )
            acts = actions(w["scores"])
            if name in ("W", "C"):
                require(
                    sum(x << i for i, x in enumerate(acts[:16])) == a["picks"][k - 1],
                    "root picks",
                )
        u, v = c["windows"]
        require(
            u["setup"] == v["setup"]
            and u["train"] < v["train"]
            and u["diagnostic"] < v["diagnostic"],
            "cumulative costs",
        )


def count_error(account, raw, y, ref, outside):
    change = abs(raw - ref) - abs(y - ref)
    account["changed"] += 1
    account["outside"] += int(outside)
    account["pre_abs"] += abs(raw - ref)
    account["post_abs"] += abs(y - ref)
    if change > EPS:
        account["help"] += 1
        account["removed"] += change
    elif change < -EPS:
        account["harm"] += 1
        account["added"] -= change
    else:
        account["equal"] += 1


def live(mask, paid):
    for i, x in enumerate(GRADE):
        yield "root_seen" if (mask >> i) & 1 else "root_missing", x, -0.04
        if (mask >> i) & 1:
            yield "continue", x, 0.20 * ((paid >> (2 * i)) & 1)


def checked_step(out, a, k, lo, hi, errors):
    name = a["arm"]
    index = k - a["h"] - 1
    paid = out["payments"][k - 1]
    # Terminal actions are cash, buyout, and one final payment per grade.
    targets = [single(0.18), single(0.08)] * 16
    targets.extend(single(0.2 * ((paid >> (2 * i + 1)) & 1)) for i in range(16))
    step = list(live(out["mask"], paid))
    if index < 0:
        targets.extend(single(row[2]) for row in step)
        return targets
    labels = a["labels"][index]
    probes = a["probes"][index] if name == "C" else [None] * 24
    for (kind, x, reward), (before, after), probe in zip(
        step, labels, probes, strict=True
    ):
        r = single(reward)
        raw, y = unpack(before), unpack(after)
        last = kind == "continue"
        if name == "S":
            lo, hi = 0.0, single(0.20 if last else 0.39)
        if name == "W":
            require(before == after, "unbounded backup")
        else:
            require(
                after == bits(min(max(raw, bellman(r, lo)), bellman(r, hi))),
                "label clamp",
            )
        if name == "C":
            action, qbits = probe
            q = unpack(qbits)
            require(
                action in (0, 1) and (not last or action == 0),
                "illegal successor action",
            )
            require(
                before == bits(bellman(r, q))
                and after == bits(bellman(r, min(max(q, lo), hi))),
                "direct backup",
            )
            opt = 0.20 * x if last else max(0.08, 0.39 * x)
            chosen = 0.20 * x if last else (0.39 * x if action else 0.08)
            for ref, v in (("opt", opt), ("chosen", chosen)):
                account = errors[STOPS[int(k > 96)], kind, ref]
                account["live"] += 1
                if before != after:
                    count_error(account, raw, y, reward + 0.95 * v, not lo <= v <= hi)
        targets.append(y)
    return targets


def first(x, y):
    return next((i for i, (a, b) in enumerate(zip(x, y, strict=True), 1) if a != b), 0)


def mechanism(out, errors):
    c, w, s = (arm(out, k) for k in ("C", "W", "S"))
    h = c["h"]
    require(c["losses"][:h] == w["losses"][:h] == s["losses"][:h], "warm prefix")
    lower, upper = float("inf"), -float("inf")
    lo = hi = 0.0
    event = 0
    for k in range(1, 193):
        ys = checked_step(out, c, k, lo, hi, errors)
        lower, upper = min(lower, min(ys)), max(upper, max(ys))
        if k % h == 0:
            lo, hi = lower, upper
        require(
            c["limits"][k - 1] == list(map(bits, [lower, upper, lo, hi])), "publication"
        )
        if k > h:
            checked_step(out, s, k, 0.0, 0.0, errors)
            checked_step(out, w, k, 0.0, 0.0, errors)
            if not event:
                a = c["labels"][k - h - 1]
                b = w["labels"][k - h - 1]
                require([j[0] for j in a] == [j[0] for j in b], "early raw divergence")
                if a != b:
                    event = k
    loss = first(c["losses"], w["losses"])
    action = first(c["picks"], w["picks"])
    require(
        all(not e or event and e >= event for e in (loss, action)),
        "early loss or policy divergence",
    )
    for a, b in zip(c["windows"], w["windows"], strict=True):
        if not event or a["step"] < event:
            require(a == b, "policy before clipping")
    return event, loss, action


def accounts():
    return collections.defaultdict(collections.Counter)
