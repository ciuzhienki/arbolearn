"""Reconstruct every interaction from the reported greedy action and fresh tickets."""

import hashlib
import io
import math
import struct
from dataclasses import dataclass

from design import ARMS, PANELS, RATES, STOPS, TASKS, TOL, mean, require, tsv
from law import DEMAND, START, outcomes, score


@dataclass
class Fit:
    task: int
    index: int
    arm: str
    rate: int
    setup: int
    milestones: dict
    error: int = 0
    failed_at: int = 0


@dataclass
class Segment:
    clocks: tuple
    counts: dict
    metrics: dict


def replay(case, arm, raw, status, old, pos, end, reward):
    graph = outcomes(case.task)
    menus, events = case.menu, case.events
    sizes = [len(menu) for menu in menus]
    restart = START[case.task]
    clips, cap, resets, terminal, random, explore, previous, heads, successor = (0,) * 9
    paid = 0
    state, carry, visited = old
    for byte in raw:
        chosen, greedy = byte & 7, (byte >> 3) & 7
        pick = events[pos]
        ticket = events[pos + 1]
        pos += 2
        size = sizes[state]
        action = greedy if pick == 255 else menus[state][pick % size]
        if greedy >= size or chosen != action:
            raise ValueError("impossible action on replay")
        heads += size
        visited[state] |= 1 << chosen
        state, cents = graph[state][chosen][ticket]
        paid += cents
        random += pick != 255
        explore += chosen != greedy
        previous += carry and chosen != greedy
        clips += (byte >> 6) & 1
        cap += byte >> 7
        successor += sizes[state]
        done = sizes[state] == 0
        if done:
            terminal += 1
            state = restart
        carry = not done and chosen == greedy
        resets += not carry
    require((end, reward) == (state, paid), "state or reward mismatch")
    require(arm == "O" or cap == 0, "unexpected cap")
    n = len(raw)
    updated = n - int(status in (2, 3, 4))
    require(updated >= 0, "failed step without event")
    counts = {
        "interactions": n,
        "updates": updated,
        "live": n - terminal,
        "current_heads": heads,
        "next_heads": successor,
        "cents": paid,
        "terminals": terminal,
        "uniform": random,
        "nongreedy": explore,
        "resets": resets,
        "prior": previous,
        "clipped": clips,
        "capped": cap,
        "states": sum(bool(mask) for mask in visited),
        "pairs": sum(mask.bit_count() for mask in visited),
    }
    if case.task:
        noise = events[pos - 2 * n + 1 : pos : 2].translate(
            bytes(DEMAND) + (b"\x00" * 236)
        )
        for x in range(5):
            counts[f"demand{x}"] = noise.count(x)
    else:
        counts["wins"] = paid // 100
    return (state, carry, visited), counts


def check(cases, raw):
    data = io.BytesIO(raw)
    payload = hashlib.sha256()

    def take(n):
        val = data.read(n)
        require(len(val) == n, "truncated panel")
        payload.update(val)
        return val

    def clocks(n):
        # The archive hash covers every clock. Retraining compares only deterministic bytes.
        data_ns = data.read(n * 8)
        require(len(data_ns) == n * 8, "truncated clocks")
        return struct.unpack(f"<{n}Q", data_ns)

    fits = []
    for case in cases:
        width = sum(map(len, case.menu))
        for a, k in case.jobs:
            arm = ARMS[a]
            require(take(4) == bytes((case.task, case.seed, a, k)), "fit order")
            fit = Fit(case.task, case.seed, arm, k, clocks(1)[0], {})
            old = (START[case.task], False, [0] * len(case.menu))
            start = 0
            for stop in STOPS:
                status, end, n, reward = struct.unpack("<BBHi", take(8))
                time = clocks(5)
                require(
                    status <= 5 and n <= stop - start and time[0] >= time[1],
                    "segment header",
                )
                if status in (0, 5):
                    require(start + n == stop, "short successful path")
                else:
                    require(
                        (status != 1 or start + n < stop) and not any(time[2:]),
                        "failure timing",
                    )
                old, counts = replay(
                    case, arm, take(n), status, old, 2 * start, end, reward
                )
                view = Segment(time, counts, {})
                fit.milestones[stop] = view
                if status:
                    fit.error = status
                    fit.failed_at = start + n + int(status == 1)
                    break
                for read in ("L", "U"):
                    points = struct.unpack(f"<{width}f", take(width * 4))
                    require(all(map(math.isfinite, points)), "nonfinite readout")
                    view.metrics[read] = score(case, points)
                start = stop
            fits.append(fit)
    require(not data.read(), "unexpected trailing record")
    return fits, payload.hexdigest()


def groups(fits):
    out = {}
    for f in fits:
        out.setdefault((f.task, f.arm, f.rate), []).append(f)
    return out


def choose(fits):
    by = groups(fits)
    selections = {}
    invalid = set()
    trials = [("task", "arm", "eta", "read", "failures", "early", "late", "mean")]
    summary = [("task", "choice", "arm", "eta", "read", "mean", "boundary")]
    for task, label in enumerate(TASKS):
        selected = {}
        best = {}
        for a, arm in enumerate(ARMS):
            options = []
            for k, rate in enumerate(RATES[a]):
                group = by[task, arm, k]
                require(len(group) == PANELS["develop"], "development sample size")
                errors = sum(f.error != 0 for f in group)
                for read in ("L", "U"):
                    values = ["-"] * 3
                    if not errors:
                        pair = [
                            mean([f.milestones[t].metrics[read][0] for f in group])
                            for t in STOPS
                        ]
                        value = mean(pair)
                        values = [f"{v:.10f}" for v in (*pair, value)]
                        options.append(((arm, k, read), value))
                    trials.append((label, arm, rate, read, errors, *values))
            if not options:
                invalid.add((task, arm))
                options = [((arm, 0, "L"), -math.inf)]
            optimum = max(y for _, y in options)
            selected[arm], best[arm] = next(
                (x, y) for x, y in options if y >= optimum - TOL
            )
        stronger = "H100" if best["H100"] > best["H1"] + TOL else "H1"
        selected["H*"] = selected[stronger]
        selections[task] = selected
        for key, (arm, k, read) in selected.items():
            summary.append(
                (
                    label,
                    key,
                    arm,
                    RATES[ARMS.index(arm)][k],
                    read,
                    f"{best[arm]:.10f}" if math.isfinite(best[arm]) else "-",
                    int(k in (0, 4)),
                )
            )
    return selections, invalid, tsv(summary), tsv(trials)
