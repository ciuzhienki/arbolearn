"""Verify the two fixed-tree bounds against their original panel summaries."""

import argparse

import relax
import screen
from screen import tasks

# Flat, original K0.25, first floor, and joint floor, all in 1/512 units.
REGRETS = {
    "Aim": (1744, 2194, 1407, 506),
    "Lights": (2222, 5934, 4323, 732),
    "all": (3966, 8128, 5730, 1238),
    "prior0": (2224, 4032, 2957, 118),
    "prior1": (1742, 4096, 2773, 1120),
    "leaf0": (1983, 1183, 577, 181),
    "leaf1": (1983, 6945, 5153, 1057),
    "model0": (1832, 3901, 2545, 540),
    "model1": (2134, 4227, 3185, 698),
}
# Missed optima, fixed modes, minimum severe losses, and maximum severe gains.
COUNTS = {
    "Aim": ((103, 150, 14, 16), (49, 30, 3, 16)),
    "Lights": ((74, 192, 68, 34), (14, 3, 12, 38)),
    "all": ((177, 342, 82, 50), (63, 33, 15, 54)),
}


def check_group(name, first, joint):
    flat, original, floor, wider = REGRETS[name]
    n = 768 if name == "all" else 384
    tasks.require(first["n"] == joint["n"] == n, f"{name} size")
    tasks.require(first["flat"] == joint["flat"] == flat, f"{name} Flat")
    tasks.require(first["ambiguous"] == 0, f"{name} nonunique original mode")
    tasks.require(
        first["original_low"] == first["original_high"] == original, f"{name} K0.25"
    )
    tasks.require(
        first["floor"] == floor and joint["floor"] == wider <= floor <= original,
        f"{name} bounds",
    )
    if name in COUNTS:
        fields = ("missed", "fixed", "severe", "wins")
        for row, expected in zip((first, joint), COUNTS[name], strict=True):
            tasks.require(tuple(row[k] for k in fields) == expected, f"{name} counts")


def verify(first, joint):
    tasks.require(
        tasks.SCALE == 512 and first.keys() == joint.keys() == REGRETS.keys(),
        "units or groups",
    )
    for task in tasks.TASKS:
        actual = tuple(screen.history(task, method) for method in ("Flat", "K0.25"))
        tasks.require(actual == REGRETS[task][:2], f"{task} historical regret")
    for group in REGRETS:
        check_group(group, first[group], joint[group])
    tasks.require(
        screen.excluded(first["all"]) and not screen.excluded(joint["all"]),
        "mean margin",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", required=True)
    parser.parse_args()
    first = screen.panel(screen.checked_salt())
    joint = relax.panel()
    verify(first, joint)
    print("group Flat K0.25 first joint")
    for group, values in REGRETS.items():
        print(group, *values)


if __name__ == "__main__":
    main()
