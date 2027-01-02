"""Independent packed Lake sampler and projection-work ledger."""

import sys
from bisect import bisect
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from struct import pack

if not Path(__file__).with_name("replay.py").exists():
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from replay import LAKE, shuffle, words

STEPS = 384
CUTS = (31, 196, 289)
STATES = tuple(i for i, tag in enumerate(LAKE) if tag in "SF")
ARMS = ("cursor", "repeat", "block", "short", "prefix", "guard")
CONTROLS = ("cursor", "block", "short", "prefix")
BATCH = {"focus": 22, "small": 10, "late": 22, "switch": 22, "unique": 11, "burst": 22}
CASES = tuple(BATCH)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def changes(seed):
    stream = words(seed ^ 0xADD5)
    kinds = [0] * 4 + [1] * 4 + [2] * 4
    shuffle(kinds, stream)
    for kind in kinds:
        split = 1 + next(stream) % 31
        for i in range(32):
            yield (kind == 1 and i >= split) or (kind == 2 and i < split)


def draws(seed):
    stream = words(seed)

    def uniform():
        return min(((next(stream) >> 11) + 0.5) / 2**53, 1 - 2**-53)

    pairs, features, menus = [], [], []
    for s in range(16):
        actions = list(range(4)) if s in STATES else []
        shuffle(actions, stream)
        menus.append(pack("<4i", *actions) if actions else b"")
        r, c = divmod(s, 4)
        next_states = (s - (c > 0), s + 4 * (r < 3), s + (c < 3), s - 4 * (r > 0))
        for a in actions:
            pairs.append((s, a, [next_states[(a + j) % 4] for j in (-1, 0, 1)]))
        features.append(
            pack(
                "<16f", *(1 if i == s else 0.25 * (uniform() - 0.5) for i in range(16))
            )
        )
    for t, drift in enumerate(changes(seed)):
        shuffle(pairs, stream)
        shift = seed + t // 8
        focus, unique, two = [], [], []
        count = Counter()
        for s, a, outcomes in pairs:
            u = uniform()
            require(min(abs(u - p / 3) for p in (1, 2)) > 1e-12, "ambiguous draw")
            row = s, a, outcomes[bisect((1 / 3, 2 / 3), u)]
            if (STATES.index(s) - shift) % 11 < 6 + shift % 6 and len(focus) < 22:
                focus.append(row)
            count[s] += 1
            if count[s] == 1:
                unique.append(row)
            if count[s] <= 2:
                two.append(row)
        small = [r for r in unique if r[0] != STATES[t % 11]]
        yield t, drift, (focus, small, two, focus, unique, two), features, menus


def inputs(rows, live, features, task, t, drift):
    states = [s for s, _, _ in rows] + live
    bits = [features[s] for s in states]
    if task == "late" and t % 32 == 31:
        require(live, "no live successor")
        for i, (s, _, _) in enumerate(rows):
            if states.index(s) < i:
                bits[i] = bits[i][:-4] + pack("<f", 0.5)
        bits[-1] = bits[-1][:-4] + pack("<f", 0.75)
    if task == "burst" or (task == "switch" and drift):
        for i, x in enumerate(bits):
            tag = (512 + t) / 1024 if task == "burst" else (32768 + 44 * t + i) / 65536
            bits[i] = x[:-4] + pack("<f", tag)
    return bits


def update(digest, rows, live, bits, menus):
    """Serialize the row layout without consulting the Rust replay."""
    n = len(rows)
    digest.update(pack("<Q", n))
    digest.update(pack(f"<{n}f", *(LAKE[z] == "G" for _, _, z in rows)))
    digest.update(b"".join(bits[:n]))
    digest.update(pack(f"<{n}i", *(a for _, a, _ in rows)))
    digest.update(bytes([bool(live)]))
    if live:
        digest.update(pack("<QQ", len(live) * 16, len(live) * 4))
        digest.update(b"".join(bits[n:]))
        digest.update(pack(f"<{n}f", *(0.95 if menus[z] else 0 for _, _, z in rows)))
        digest.update(pack(f"<{len(live) + 1}Q", *range(0, len(live) * 4 + 1, 4)))
        digest.update(b"".join(menus[z] for z in live))


def segment(rows, width, first, arm, costs):
    """Return the end of the prefix, its catalog size, and where selection resumes."""
    if arm in ("cursor", "repeat"):
        return first, 0, len(rows)
    if arm == "guard":
        costs["guards"] += 1
        current = rows[first][:width]
        if current[0] not in current[1:]:
            costs["comparisons"] += width - 1
            costs["skips"] += 1
            return first, 0, first + 1
        costs["comparisons"] += current.index(current[0], 1)
    span = 8 if arm == "short" else 32
    stop = min((first // span + 1) * span, len(rows))
    costs["attempts"] += 1
    before = costs["probes"]
    keys = set()
    for t in range(first, stop):
        union = keys.union(rows[t])
        if len(union) > width:
            room = width - len(keys)
            additions = list(dict.fromkeys(x for x in rows[t] if x not in keys))
            probes = 1 + rows[t].index(additions[room])
            costs["probes"] += probes
            costs["misses"] += 1
            costs["last"] += int(t + 1 == stop and probes == len(rows[t]))
            if arm in ("block", "short"):
                costs["discarded"] += costs["probes"] - before
                return first, 0, stop
            costs["discarded"] += probes
            return t, len(keys), t + 1
        keys = union
        costs["probes"] += len(rows[t])
    return stop, len(keys), stop


def ledger(rows, width, arm):
    fields = (
        "guards comparisons skips attempts probes misses last discarded tables "
        "indexed refreshes hidden heads payload restored"
    )
    costs = dict.fromkeys(fields.split(), 0)
    first = 0
    cuts = CUTS if arm == "resume" else ()
    method = "guard" if cuts else arm
    while first < len(rows):
        end, count, finish = segment(rows, width, first, method, costs)
        stop = min(finish, next((c for c in cuts if c > first), len(rows)))
        used = min(stop, end)
        if count:
            costs["tables"] += 1
            costs["indexed"] += used - first
            refresh = 1 + (used - 1) // 28 - first // 28
            costs["refreshes"] += refresh
            projects = count * (used - first + refresh)
            costs["hidden"] += projects
            costs["heads"] += 4 * projects
            # The starts vector is indexed by the absolute update number.
            indices = end + 1 + sum(map(len, rows[first:end]))
            floats = (16 + 127 + 8) * count + (21 * 127 + 4)
            costs["payload"] = max(costs["payload"], 4 * floats + 8 * indices)
        cursors = stop - used
        live = sum(map(len, rows[used:stop])) - width * cursors
        costs["hidden"] += width * cursors + 2 * live
        costs["heads"] += width * cursors + 8 * live
        costs["restored"] += int(stop in cuts)
        first = stop
    return costs


@lru_cache(maxsize=84)
def sample(seed):
    initial = pack("<QQQBddQ", 16, 4, STEPS, 1, 1.0, 0.004, 28)
    identity = {task: sha256(initial) for task in CASES}
    sequence = {task: [] for task in CASES}
    for t, drift, subsets, features, menus in draws(seed):
        for task, rows in zip(CASES, subsets, strict=True):
            require(len(rows) == BATCH[task], "wrong replay length")
            live = [z for _, _, z in rows if menus[z]]
            bits = inputs(rows, live, features, task, t, drift)
            update(identity[task], rows, live, bits, menus)
            sequence[task].append(bits)
    return {
        task: (
            identity[task].hexdigest(),
            {a: ledger(rows, BATCH[task], a) for a in (*ARMS, "resume")},
        )
        for task, rows in sequence.items()
    }
