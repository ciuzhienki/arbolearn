"""Review every deployment, placement, and measurement in a graph."""

from typing import NamedTuple

from graph import Audit, optimal
from study import STATES, WIDTH, allocate, order, require


class Run(NamedTuple):
    panel: str
    index: int
    arm: str
    plan: str
    value: float
    optimum: float
    choices: bytes
    reachable: int
    visits: int
    initial: int
    recurrent: int
    depth: int
    admitted: int
    tried: int
    hits: int
    zero_score: int
    schedule_ns: int
    search_ns: int
    preparation_ns: int
    frozen: float
    estimated_mass: float
    old_mass: float
    new_mass: float
    actual_ns: int


def vector(s):
    return tuple(map(int, s.split(",")))


def coverage(scores, mask):
    # Stored priors are rounded to single precision before root sorting.
    inside = [q for i, q in enumerate(scores) if mask >> i & 1]
    outside = [q for i, q in enumerate(scores) if not mask >> i & 1]
    require(
        not outside
        or max(outside) - min(inside) < 1e-6 * (max(scores) - min(scores)) + 1e-9,
        "candidate order",
    )


def decision(row, key, audit, meta, job):
    b, arm, plan = key
    panel, task, index, seed = job
    n = STATES[task]
    require(
        row[:4] == ["D", str(b), arm, plan] and len(row) == 7 + n, "deployment order"
    )
    sched, tree = map(int, row[4:6])
    require(
        min(sched, tree) >= 0 and (tree > 0 if b else tree == sched == 0),
        "decision time",
    )
    slots = list(map(vector, row[7:]))
    policy = bytes(s[0] for s in slots)
    require(max(policy) < WIDTH[task], "illegal action")
    quota = allocate(arm, b, audit.d, audit.g, seed)
    if arm == "zero":
        audit.anchor(policy)
    if arm == "pooled":
        optimal(audit.pooled, policy)
    visits = initial = recurrent = depth = covered = tried = hits = idle = 0
    if plan != "-":
        _, cap, horizon = plan.split("-")
    for i, ((action, v, rows, h, mask, visited), allowed) in enumerate(
        zip(slots, quota, strict=True)
    ):
        require(v == (0 if arm == "direct" else allowed), "visit allocation")
        action_bit = 1 << action
        optimal_mask = audit.preferred[i]
        hits += bool(optimal_mask & action_bit)
        if not v:
            require((rows, h, mask, visited) == (0, 0, 0, 0), "spurious inference")
            if arm == "direct" and allowed:
                q = audit.first[i]
                require(max(q) - q[action] < 1e-9, "direct readout")
            elif arm != "pooled":
                require(action == audit.zero[i], "wrong fallback")
            continue
        visits += v
        initial += 1
        recurrent += rows
        depth = max(depth, h)
        require(
            0 < h <= rows <= v and (not int(horizon) or h <= int(horizon)),
            "invalid deployment depth",
        )
        require(
            0 < mask < 1 << WIDTH[task]
            and mask.bit_count() == min(WIDTH[task], int(cap))
            and 0 < visited <= mask
            and not visited & ~mask
            and visited & action_bit
            and visited.bit_count() == min(v, mask.bit_count()),
            "candidate or visit mask",
        )
        coverage(audit.mean[i], mask)
        covered += bool(mask & optimal_mask)
        tried += bool(visited & optimal_mask)
        idle += v * int(audit.d[i] * audit.g[i] == 0)
    value, occupancy, frozen, reachable = audit.deploy(policy)
    require(abs(value - float(row[6])) < 1e-9, "deployed return")

    def mass(weights):
        return sum(x for x, k in zip(weights, slots, strict=True) if k[1]) / sum(
            weights
        )

    _, fit, model, pooled = meta
    preparation = pooled if arm == "pooled" else fit + model * int(bool(visits))
    return Run(
        panel,
        index,
        arm,
        plan,
        float(row[6]),
        audit.maximum[audit.start],
        policy,
        reachable,
        visits,
        initial,
        recurrent,
        depth,
        covered,
        tried,
        hits,
        idle,
        sched,
        tree,
        preparation,
        frozen,
        mass(audit.estimate),
        mass(audit.old),
        mass(occupancy),
        sched + tree + preparation,
    )


def collect(stream, job, selection, signature):
    def read(tag):
        row = next(stream, None)
        require(row and row[0] == tag, "missing or malformed graph")
        fields = row[:5] if tag == "G" else row[:4] + row[6:] if tag == "D" else row
        signature.update(("\t".join(fields) + "\n").encode())
        return row

    header = read("G")
    require(header[1:5] == list(map(str, job)) and len(header) == 9, "graph key")
    clocks = tuple(map(int, header[5:]))
    require(min(clocks) > 0, "preparation cost")
    _, task, _, seed = job
    audit = Audit(task, seed, tuple(map(vector, read("F")[1:])))
    rows = {}
    seen = {}
    for key in order(task, seed, selection):
        row = read("D")
        item = decision(row, key, audit, clocks, job)
        if item.visits:
            for j, slot in enumerate(row[7:]):
                if slot.split(",")[1] == "0":
                    continue
                k = j, key[-1], slot.split(",")[1]
                require(
                    seen.setdefault(k, slot) == slot,
                    "inconsistent repeated root search",
                )
        rows[key] = item
    return rows, clocks
