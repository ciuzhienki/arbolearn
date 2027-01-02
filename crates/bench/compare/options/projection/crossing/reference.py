"""Replay the uniform policy and bound every return using the same physical lights."""

import runpy
import sys
from collections import defaultdict
from math import fsum
from pathlib import Path

from audit import ARMS_SCORED, GATES, LAWS, PANELS, read_fits, require

words = runpy.run_path("docs/performance/budget/menus/means/oracle.py")["words"]


def samples(seed):
    stream = words(seed)
    actions = words(next(stream))
    dynamics = words(next(stream))
    # Entry indices count physical steps from one. A light flip applies to the next step.
    green = [False]
    current = True
    moves = []
    for t in range(1, 65):
        green.append(current)
        current ^= next(dynamics) >> 62 == 0
        if next(actions) >> 63:
            moves.append(t)
    for gate in GATES:
        # The earliest possible arrival crosses on the first green from step gate.
        first = green.index(True, gate) if any(green[gate:]) else 65
        earliest = first + 8 - gate
        safe = 0.97 ** (earliest - 1) if earliest <= 64 else 0.0
        # Uniform play needs gate - 1 advances, a green advance, then 8 - gate further advances.
        index = gate - 1
        attempted = moves[index] if index < len(moves) else 65
        while index < len(moves) and not green[moves[index]]:
            index += 1
        index += 8 - gate
        arrival = moves[index] if index < len(moves) else 65
        for law in LAWS:
            end = arrival
            hit = law == "fail" and attempted <= 64 and not green[attempted]
            if hit:
                end = attempted
            reward = 0.97 ** (end - 1) if not hit and end <= 64 else 0.0
            east = 0.0 if law == "fail" and not green[gate] else safe
            yield (law, gate), (min(end, 64), reward, end > 64, safe, east)


def check(root):
    starts = all_east = 0
    fits = read_fits(root)
    for blocks in PANELS.values():
        for block in blocks:
            for offset, count in [(10000, 256), (20000, 1024)]:
                logs = defaultdict(list)
                for i in range(count):
                    for key, sample in samples(block * 100000 + offset + i):
                        logs[key].append(sample)
                        starts += 1
                for (law, gate), rows in logs.items():
                    key = (block, law, gate)
                    fit = fits[key]
                    steps, rewards, timeouts, safe, east = zip(*rows, strict=True)
                    field = "u_steps" if count == 1024 else "u_validation_steps"
                    require(int(fit[field]) == sum(steps), f"{key} uniform {field}")
                    if count == 256:
                        continue
                    require(int(fit["u_timeouts"]) == sum(timeouts), f"{key} timeouts")
                    require(
                        int(fit["u_failures"]) == rewards.count(0), f"{key} failures"
                    )
                    require(
                        abs(float(fit["u"]) - fsum(rewards) / count) < 1e-10, f"{key} J"
                    )
                    bound = fsum(safe) / count
                    for arm in ARMS_SCORED:
                        value = float(fit[arm])
                        require(value <= bound + 1e-10, f"{key} {arm} earliest arrival")
                        if arm in fit["east"]:
                            require(
                                abs(value - fsum(east) / count) < 1e-10,
                                f"{key} {arm} east",
                            )
                            all_east += 1
    print(f"Uniform starts {starts}, uninterrupted all-east rows {all_east}")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
