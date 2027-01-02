"""Validate a complete endplay worker transcript against its ordered requests."""

import math
import re
from pathlib import Path

if __package__:
    from .training.source import Board, children, require
else:
    from training.source import Board, children, require

LIMIT = 256
TREE = {f"{rule}{k}" for rule in "TVUPQRM" for k in (4, 16)} | {"W16"}
FLAT = {"A": 1, "F4": 4, "F8": 8}
RECURSIVE = {"K25", "K1"}
EPS = 1e-6


def _uint(word, bits=64):
    require(re.fullmatch(r"0|[1-9][0-9]*", word), "expected an unsigned integer")
    value = int(word)
    require(value < 1 << bits, "integer overflow")
    return value


def _real(word):
    require(
        re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", word),
        "invalid floating point field",
    )
    x = float(word)
    require(math.isfinite(x), "nonfinite value")
    return x


def _line(stream, *prefix):
    line = stream.readline()
    require(line.endswith("\n") and "\r" not in line, "missing or truncated record")
    fields = line[:-1].split("\t")
    require(fields[: len(prefix)] == list(map(str, prefix)), f"expected {prefix}")
    return fields[len(prefix) :]


def _request(command, size):
    require(command.isascii() and command.isprintable(), "invalid command")
    key, name, b, c, s, count, seed, audit = command.split()
    budget, cap, start, n = map(_uint, (b, c, s, count))
    _uint(seed)
    require(audit in ("true", "false"), "invalid audit mode")
    require(n and start + n <= size, "invalid board range")
    if name == "X":
        require(n <= LIMIT, "too many raw score inputs")
    elif name not in ("L", "D"):
        require(cap, "zero search cap")
        if name in TREE:
            require(0 < budget < 2**32 and cap == 1, "tree budget or cap")
        elif name in RECURSIVE:
            require(budget < 2**32 - 1, "recursive credit overflow")
        elif name in ("F4", "F8"):
            require(budget > 0 and budget % 8 == 0, "flat budget")
        else:
            require(name in ("A", "Z"), "unknown method")
    return key, name, budget, cap, range(start, start + n), audit == "true"


def _labels(stream, key, indices, legal, early, full, first):
    (ns,) = _line(stream, "E", key)
    ns = _uint(ns, 128)
    require(ns > 0, "empty solver time")
    labels = {}
    for i in indices:
        row = {}
        moves = legal[i]
        for expected in [None] if early else moves:
            action, score = _line(stream, "L", key, i)
            a = _uint(action)
            require(a in moves and (early or a == expected), "wrong label coverage")
            require(score in ("-1", "0", "1"), "invalid win/draw/loss label")
            row[a] = int(score)
        if early:
            require(first.setdefault(i, row) == row, "inconsistent early solution")
            if -1 in row.values():
                require(next(iter(row)) == next(iter(moves)), "wrong first loss")
        else:
            require(full.setdefault(i, row) == row, "inconsistent full solution")
        labels[i] = row
    return {"ns": ns, "labels": labels}


def _scores(stream, key, indices):
    scores = {}
    for i in indices:
        row = list(map(_real, _line(stream, "X", key, i)))
        require(
            len(row) == 66
            and max(map(abs, row)) <= 3.402824e38
            and abs(row[65]) <= 1 + EPS,
            "invalid model output",
        )
        scores[i] = row
    return {"scores": scores}


def _halving(width, budget):
    # Phase totals determine the sorted counts even when survivors depend on Q.
    # See src/alloc/_halving.rs. The last two survivors share the remainder.
    nominal = budget // (width - 1).bit_length()
    counts = [0] * width
    while budget:
        spend = budget if width == 2 else min(budget, max(1, nominal // width) * width)
        rounds, extra = divmod(spend, width)
        for i in range(width):
            counts[i] += rounds + (i < extra)
        budget -= spend
        width = max(2, width // 2)
    return [v for v in counts if v]


def _decision(fields, moves, name, budget):
    action, value, transitions, depth, *options = fields
    action, value = _uint(action), _real(value)
    t, d = _uint(transitions, 32), _uint(depth, 32)
    require(action in moves and abs(value) <= 1 + EPS, "invalid choice or value")
    policy, counts = {}, {}
    for move, word in zip(moves, options, strict=True):
        slot, prob, votes = word.split(":")
        require(_uint(slot) == move, "wrong policy coverage")
        policy[move] = _real(prob)
        counts[move] = _uint(votes, 32)
    require(
        0 <= min(policy.values())
        and max(policy.values()) <= 1 + EPS
        and abs(math.fsum(policy.values()) - 1) <= EPS,
        "invalid policy",
    )
    total = sum(counts.values())
    visited = sorted((v for v in counts.values() if v), reverse=True)
    # A root starts with a placement. At most one pass separates placements.
    require(d <= min(t, 27) and bool(d) == bool(t), "invalid search depth")
    if name == "Z" or (name in RECURSIVE and not budget):
        require(not total and not t and min(policy.values()) > 0, "direct prior work")
    elif name in FLAT:
        horizon = FLAT[name]
        tickets = len(moves) if name == "A" else budget // horizon
        require(
            total == tickets
            and max(counts.values()) - min(counts.values()) <= 1
            and counts[action]
            and all(p == (a == action) for a, p in policy.items()),
            "wrong flat tickets or recommendation",
        )
        require(1 <= d <= horizon and tickets + d - 1 <= t <= d * tickets, "flat work")
    else:
        require(
            total == budget
            and counts[action]
            and len(visited) + d - 1 <= t <= budget
            and 1 <= d <= visited[0]
            and (d > 1 or t == len(visited)),
            "invalid credits, visits or transitions",
        )
        if name in TREE:
            # The training policy can put mass on unvisited actions.
            width = min(len(moves), int(name[1:]))
            require(
                visited == _halving(width, budget) and counts[action] == visited[0],
                "halving votes",
            )
        else:
            require(
                all(counts[a] or not p for a, p in policy.items()),
                "unassigned posterior",
            )
    if name == "Z" or name in RECURSIVE:
        require(action == max(policy, key=policy.get), "wrong first policy maximum")
    return {
        "action": action,
        "value": value,
        "transitions": t,
        "depth": d,
        "policy": policy,
        "counts": counts,
    }


def _chunks(size):
    q, r = divmod(size, LIMIT)
    return [LIMIT] * q + ([r] if r else [])


def _batches(reply, name, budget, cap):
    rows, calls = reply["rows"], reply["calls"]
    n, waves, terminal = len(rows), reply["waves"] - 1, reply["terminal"]
    model = sum(calls)
    steps = [v["transitions"] for v in rows.values()]
    depth = max(v["depth"] for v in rows.values())
    require(model + terminal == n + sum(steps), "missing or padded rows")
    root = _chunks(n)
    require(calls[: len(root)] == root, "root model calls")
    tail = calls[len(root) :]
    require(depth <= waves <= sum(steps) and max(steps) <= cap * waves, "invalid waves")
    require(waves <= len(tail) + terminal, "empty wave")
    # A short physical call ends its wave. All-terminal waves have no physical call.
    used = minimum = 0
    for size in tail:
        require(0 < size <= min(LIMIT, n * cap), "invalid model batch")
        if not used or used + size > n * cap:
            minimum += 1
            used = 0
        used = used + size if size == LIMIT else 0
    require(minimum <= waves, "too many batches for the waves")

    if name in TREE:
        require(waves <= budget, "too many tree waves")
    else:
        require(waves <= max(steps), "excess waves")
    if name in RECURSIVE:
        if cap >= budget:
            require(waves == depth, "recursive breadth-first waves")
        if not terminal:
            width = sum(
                min(cap, sum(v > 0 for v in r["counts"].values()))
                for r in rows.values()
            )
            batches = _chunks(width)
            require(tail[: len(batches)] == batches, "recursive opening wave")
    if name == "A":
        require(waves == (max(steps) + cap - 1) // cap, "one-step waves")
    if name.startswith("F") and cap >= budget // FLAT[name]:
        require(waves == depth, "flat parallel waves")
    if not terminal and (name in TREE or (name in RECURSIVE and cap == 1)):
        require(waves == max(steps) and tail == root * waves, "serial work")
    if not terminal and name in FLAT:
        horizon = FLAT[name]
        tickets = [t // horizon for t in steps]
        rounds = range(0, max(tickets), cap)
        require(waves == len(rounds) * horizon, "flat waves")
        expected = []
        for start in rounds:
            size = sum(min(cap, max(0, t - start)) for t in tickets)
            expected.extend(_chunks(size) * horizon)
        require(tail == expected, "flat batch sizes")


def _account(reply, boards, legal, name, budget, audit):
    rows = reply["rows"]
    seen = {boards[i] for i in rows} if audit else set()
    term_min = term_max = 0
    for i, row in rows.items():
        t, d = row["transitions"], row["depth"]
        horizon = FLAT.get(name)
        nominal = len(legal[i]) if name == "A" else 0 if name == "Z" else budget
        first = lost = 0
        for move, count in row["counts"].items():
            if not count:
                continue
            child = legal[i][move]
            if not child[0]:  # A placement can wipe out the opponent.
                first += count if horizon else 1
                lost += count * (horizon - 1) if horizon else count - 1
            elif audit:
                seen.add(child)
        require(t + lost <= nominal, "work after a terminal child")
        missing = nominal - t - lost
        if horizon:
            tickets = sum(row["counts"].values())
            # Each remaining short path uses at least two transitions. If the deepest path is short, every ticket ended at a terminal.
            if d < horizon:
                term_min += tickets
            else:
                term_min += first + (
                    1 + (missing - 1) // (horizon - 2) if missing else 0
                )
            term_max += tickets
        else:
            # Credits left deeper in the tree require a terminal below a live child.
            children_visited = sum(count > 0 for count in row["counts"].values())
            term_min += first + bool(missing)
            term_max += first + t - children_visited - max(0, d - 2)
    model = sum(reply["calls"])
    terminal = reply["terminal"]
    require(term_min <= terminal <= term_max, "inconsistent terminal work")
    unique = reply["unique"]
    require(
        len(seen) <= unique <= model if audit else unique == 0, "invalid unique count"
    )
    if name in ("Z", "A"):
        require(unique == len(seen) and terminal == term_min, "direct accounting")


def _query(stream, key, indices, name, budget, cap, audit, boards, legal):
    ns, waves, terminal, model_ns, unique, *calls = _line(stream, "Q", key)
    ns, model_ns = _uint(ns, 128), _uint(model_ns, 128)
    require(0 < model_ns <= ns, "invalid model time")
    reply = {
        "ns": ns,
        "waves": _uint(waves),
        "terminal": _uint(terminal),
        "model_ns": model_ns,
        "unique": _uint(unique),
        "calls": list(map(_uint, calls)),
        "rows": {},
    }
    for i in indices:
        reply["rows"][i] = _decision(_line(stream, "R", key, i), legal[i], name, budget)
    _batches(reply, name, budget, cap)
    _account(reply, boards, legal, name, budget, audit)
    return reply


def read(
    path: Path,
    boards: list[Board],
    commands: list[str],
    labels: dict[int, dict[int, int]] | None = None,
) -> tuple[int, dict[str, dict]]:
    """Read one complete stdout file. Cross-check D against full labels in either order.

    With no full labels, the transcript alone cannot establish a unique solution or recover the boards reached at hidden intermediate depths.
    """
    legal = [children(board) for board in boards]
    replies, first = {}, {}
    full = dict(labels or {})
    with path.open("r", encoding="ascii", newline="") as stream:
        (ready,) = _line(stream, "READY", len(boards))
        ready_ns = _uint(ready, 128)
        require(ready_ns > 0, "empty startup time")
        for command in commands:
            key, name, budget, cap, indices, audit = _request(command, len(boards))
            require(key not in replies, "duplicate request id")
            try:
                if name in ("L", "D"):
                    result = _labels(
                        stream, key, indices, legal, name == "D", full, first
                    )
                elif name == "X":
                    result = _scores(stream, key, indices)
                else:
                    result = _query(
                        stream, key, indices, name, budget, cap, audit, boards, legal
                    )
                require(not _line(stream, "END", key), "extra fields after END")
            except ValueError as e:
                raise ValueError(f"{key}: {e}") from e
            replies[key] = result
        require(not stream.read(1), "trailing record")
    require(not labels or first.keys() <= full.keys(), "missing reference for D")
    for i, row in full.items():
        require(
            type(i) is int
            and 0 <= i < len(legal)
            and isinstance(row, dict)
            and row.keys() == legal[i].keys()
            and all(type(a) is type(v) is int and -1 <= v <= 1 for a, v in row.items()),
            "invalid reference labels",
        )
        if i in first:
            a = max(legal[i], key=row.get)
            require(first[i] == {a: row[a]}, "D is not the first optimal move")
    return ready_ns, replies
