"""Verify the exact Lake sampler and timing records using the standard library."""

import math
import re
import sys
from bisect import bisect
from functools import cache
from hashlib import sha256
from pathlib import Path
from struct import pack

if not Path(__file__).with_name("replay.py").exists():
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from replay import LAKE, payload, shuffle, words

BATCHES = (10, 11, 22, 44)
ARMS = ("cursor", "cache", "fresh", "repeat")
STEPS = 384
REFRESHES = (STEPS + 27) // 28
STATES = tuple(i for i, tag in enumerate(LAKE) if tag in "SF")
INTERVALS = ("built", "prepared", "advanced", "exported", "elapsed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    return type(value) is int and value > 0


def check_digest(value):
    require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "digest")


def check_seeds(seeds, commitment):
    require(
        len(seeds) == len(set(seeds)) == 38
        and all(positive(s) and 10**7 <= s < 10**9 for s in seeds),
        "seed list",
    )
    lines = "".join(f"{seed}\n" for seed in seeds).encode()
    require(sha256(lines).hexdigest() == commitment, "seed commitment")


def order(values, shift):
    return [values[(i + shift) % 4] for i in (0, 1, 3, 2)]


def packed(rows, features, menus):
    """Independently serialize a batch following checkpoint::replay_digest."""
    n = len(rows)
    live = [z for _, _, z in rows if menus[z]]
    data = bytearray(pack("<Q", n))
    data.extend(pack(f"<{n}f", *(LAKE[z] == "G" for _, _, z in rows)))
    data.extend(b"".join(features[s] for s, _, _ in rows))
    data.extend(pack(f"<{n}i", *(a for _, a, _ in rows)))
    data.append(int(bool(live)))
    if live:
        data.extend(pack("<QQ", len(live) * 16, len(live) * 4))
        data.extend(b"".join(features[z] for z in live))
        data.extend(pack(f"<{n}f", *(0.95 if menus[z] else 0.0 for _, _, z in rows)))
        data.extend(pack(f"<{len(live) + 1}Q", *range(0, len(live) * 4 + 1, 4)))
        data.extend(b"".join(menus[z] for z in live))
    return data, live


@cache
def sampler(seed, steps=STEPS):
    stream = words(seed)

    def ticket():
        return min(((next(stream) >> 11) + 0.5) / 2**53, 1 - 2**-53)

    sweep, features, menus = [], [], []
    for s in range(16):
        actions = list(range(4)) if s in STATES else []
        shuffle(actions, stream)
        menus.append(pack("<4i", *actions) if actions else b"")
        r, c = divmod(s, 4)
        dest = (s - (c > 0), s + 4 * (r < 3), s + (c < 3), s - 4 * (r > 0))
        for a in actions:
            sweep.append((s, a, tuple(dest[(a + j) % 4] for j in (-1, 0, 1))))
        features.append(
            pack(
                "<16f", *(1.0 if i == s else 0.25 * (ticket() - 0.5) for i in range(16))
            )
        )
    initial = pack("<QQQBddQ", 16, 4, steps, 1, 1.0, 0.004, 28)
    digests = {b: sha256(initial) for b in BATCHES}
    counts = dict.fromkeys(BATCHES, 0)
    abandon = 0
    seen = set()
    probes = 0
    for t in range(steps):
        shuffle(sweep, stream)
        used = [0] * 16
        groups = {b: [] for b in BATCHES}
        for s, a, outcomes in sweep:
            draw = ticket()
            require(min(abs(draw - p / 3) for p in (1, 2)) > 1e-12, "ambiguous draw")
            row = (s, a, outcomes[bisect((1 / 3, 2 / 3), draw)])
            used[s] += 1
            groups[44].append(row)
            if used[s] <= 2:
                groups[22].append(row)
            if used[s] == 1:
                groups[11].append(row)
                if s != STATES[t % 11]:
                    groups[10].append(row)
        for batch, rows in groups.items():
            data, live = packed(rows, features, menus)
            digests[batch].update(data)
            counts[batch] += len(live)
            if batch == 10 and not abandon:
                for s in [s for s, _, _ in rows] + live:
                    seen.add(s)
                    probes += 1
                    if len(seen) > 10:
                        abandon = probes
                        break
    return {
        b: (counts[b], digests[b].hexdigest(), abandon if b == 10 else 0)
        for b in BATCHES
    }


def check_row(row, seed, trial, batch):
    require(
        (row["seed"], row["trial"], row["batch"], row["steps"])
        == (seed, trial, batch, STEPS),
        "wrong seed, position or shape",
    )
    require(
        all(positive(row[k]) for k in ("common", "check", "generation")),
        "shared timing",
    )
    check_digest(row["replay"])
    live, identity, abandon = sampler(seed)[batch]
    require(row["replay"] == identity, "packed replay digest")
    require(row["abandon_at"] == abandon, "index abandonment")
    require(row["live"] == live, "successor count")
    shift = trial + trial // 4 + BATCHES.index(batch)
    expected = order(ARMS, shift)
    require([r["arm"] for r in row["timings"]] == expected, "path order")
    first = row["timings"][0]
    for timing in row["timings"]:
        times = [timing[k] for k in INTERVALS]
        require(
            all(type(t) is int and t >= 0 for t in times)
            and times[-1] > 0
            and times == sorted(times),
            "timers",
        )
        arm = timing["arm"]
        indexed = arm in ("fresh", "cache")
        active = indexed and batch >= 11
        memory = payload("lake", STEPS, live) - (44 - batch) * STEPS * 8
        refreshes = STEPS if arm == "fresh" else REFRESHES
        require(
            timing["fallback"] is (indexed and not active)
            and timing["catalog"] == (11 if active else 0)
            and timing["payload"] == (memory if active else 0)
            and timing["refreshes"] == (refreshes if active else 0),
            "catalog or target count",
        )
        for field in ("losses", "state"):
            check_digest(timing[field])
            require(timing[field] == first[field], "numerical disagreement")
        actions = timing["greedy"]
        require(
            actions == first["greedy"]
            and len(actions) == 11
            and all(type(a) is int and 0 <= a < 4 for a in actions),
            "greedy policy disagreement",
        )


def check_rows(rows, seeds, warmup, first=0):
    require(len(rows) == 4 * len(seeds), "incomplete panel")
    processes = set()
    for i, seed in enumerate(seeds):
        trial = first + i
        block = rows[i * 4 : i * 4 + 4]
        process = block[0]["process"]
        require(
            all(row["process"] == process for row in block)
            and process["warmup"] == warmup
            and positive(process["pid"])
            and process["pid"] not in processes
            and positive(process["tick_ns"])
            and positive(process["median_tick_ns"])
            and process["tick_ns"] <= process["median_tick_ns"],
            "per-seed process or clock",
        )
        processes.add(process["pid"])
        require(len({row["generation"] for row in block}) == 1, "shared generation")
        require(len({row["replay"] for row in block}) == 4, "duplicate replay")
        for row, batch in zip(block, order(BATCHES, trial), strict=True):
            check_row(row, seed, trial, batch)
    return processes


def check_load(endpoint):
    load = endpoint["load"]
    pressure = endpoint["pressure_10s"]
    require(
        len(load) == 3
        and all(0 <= m < math.inf for m in load)
        and load[0] <= 1.75
        and pressure is not None
        and 0 <= pressure <= 10,
        "CPU pressure or system load",
    )


def check_panel(header, rows, seeds, warmup):
    require(
        header["version"] == 2 and positive(header["elapsed_ns"]),
        "panel version or duration",
    )
    check_load(header["before"])
    check_load(header["after"])
    ids = check_rows(rows, seeds, warmup)
    launches = header["launches"]
    require(len(launches) == len(seeds), "process count")
    total = 0
    for i, launch in enumerate(launches):
        block = rows[4 * i : 4 * i + 4]
        check_load(launch["before"])
        check_load(launch["after"])
        fits = sum(t["elapsed"] for r in block for t in r["timings"])
        require(
            positive(launch["elapsed_ns"])
            and fits < launch["elapsed_ns"]
            and launch["pid"] == block[0]["process"]["pid"],
            "process accounting",
        )
        total += launch["elapsed_ns"]
    require(total <= header["elapsed_ns"], "impossible panel duration")
    return ids
