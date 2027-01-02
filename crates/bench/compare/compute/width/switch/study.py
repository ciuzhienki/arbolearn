"""Replay the paired execution scenarios after verifying every charged observation."""

import csv
import gzip
import json
from typing import NamedTuple

import policy
from oracle import Stream
from plan import DRAWS, digest, require, sources
from policy import HERE
from selection import prior

COUNTS = {"blind-a": 2048, "blind-b": 2048}
RULES = ("positive", "equal", "cap", "price", "greedy", "shared", "random")
REPLAY = ("w4", "w4-shared")
METHODS = ("zero", "search", *RULES, *REPLAY)
SCENARIOS = ("stable", "drift")


def jobs(salts, panel):
    for i in range(COUNTS[panel]):
        yield panel, i, int(digest(f"switch:{salts[panel]}:{i}".encode())[:16], 16)


def registration(salts):
    require(
        set(salts) == set(COUNTS) and len(set(salts.values())) == len(COUNTS), "salts"
    )
    for s in salts.values():
        require(len(s) == 64 and bytes.fromhex(s).hex() == s, "salt format")
    known = set(range(10_000, 10_064))
    floor = prior.prior
    previous = prior.samples.panels.previous
    for module in (
        floor.plan,
        floor.run,
        floor,
        previous,
        prior.before,
        prior.design,
        prior,
    ):
        old = json.loads((module.HERE / "seeds.json").read_text())
        if module is prior:
            require(
                module.registration(old)
                == json.loads((module.HERE / "registration.json").read_text()),
                "changed planner",
            )
        if module in (floor, previous):
            items = module.jobs(old)
        elif module is prior.before:
            items = (
                job
                for p in old
                for job in module.tasks(old, p, "1" if p.startswith("blind") else "-")
            )
        else:
            items = (job for p in old for job in module.jobs(old, p))
        known.update(x[2] for x in items)
    for p in COUNTS:
        for _, _, seed in jobs(salts, p):
            require(seed not in known, "overlap")
            known.add(seed)
    return {
        "reviewed_implementation_sha256": "9f19930abaf17ed4ec18a1c9537994fdb5454f402dbf36fba0d88d318c502f4f",
        "reviewed_draft_sha256": "9e1fb3e36f584333209b7cc50e1d4af0daf3666e180638fcbdd19688a9c479ce",
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "seed_sha256": {p: digest(s.encode()) for p, s in salts.items()},
        "sources": sources(
            [
                *(
                    prior.HERE / name
                    for name in (
                        "registration.json",
                        "records.sha256",
                        "seeds.json",
                        "selected.tsv",
                    )
                ),
                *(
                    HERE / name
                    for name in (
                        "selected.tsv",
                        "build.py",
                        "main.rs",
                        "policy.py",
                        "selection.py",
                        "study.py",
                        "review.py",
                        "test_switch.py",
                        "calibrate.py",
                        "calibration.txt",
                    )
                ),
            ]
        ),
    }


class Pool(NamedTuple):
    panel: str
    index: int
    truth: dict
    actions: dict
    safe: dict
    timing: dict
    excluded: tuple
    predicted: dict


def drift(truth, seed):
    draw = Stream(int(digest(f"switch-drift:{seed}".encode())[:16], 16))

    def change(x):
        flip = draw.uniform() < 1 / 32
        y = 9 * draw.uniform()
        return y if flip else x

    return tuple(tuple(change(x) for x in menu) for menu in truth)


def proposal(counts, paid, zero):
    order = sorted(range(32), key=lambda i: -counts[i])[: len(paid)]
    candidate = max(
        zip(order, paid, strict=True), key=lambda pair: counts[pair[0]] + pair[1]
    )[0]
    return (
        candidate,
        policy.evidence(counts, paid, zero, candidate),
        int(zero not in order),
    )


def read(path, tasks, controls, signature):
    require(path.is_file(), f"missing panel at {path}")
    with gzip.open(path, "rt", encoding="ascii") as stream:
        lines = csv.reader(stream, delimiter="\t")
        tag, table_ns, *values = next(lines)
        rates = policy.rates()
        require(
            tag == "T"
            and int(table_ns) > 0
            and list(map(int, values)) == [rates[k] for k in sorted(rates)],
            "risk integration",
        )
        for panel, index, seed in tasks:
            mark, key, slot, s, fit, draws, common = next(lines)
            require(
                (mark, key, int(slot), int(s)) == ("P", panel, index, seed),
                "pool identity",
            )
            require(
                int(fit) > 0 and int(common) > 0 and int(draws) == DRAWS["contracts"],
                "fit and evidence",
            )
            signature.update(f"{panel}\t{index}\t{seed}\n".encode())
            menus = list(prior.samples.inputs(lines, seed))
            times = {
                "common": int(common),
                "fit": int(fit),
                "table": int(table_ns) if not index else 0,
            }
            arms = {}
            order = ("zero", "w8") if index % 2 == 0 else ("w8", "zero")
            for name in order:
                row = next(lines)
                k = 8 if name == "w8" else 0
                arm = prior.samples.check(row, name, (k,) * 8, menus, signature)
                require(not arm.assign, "unexpected scheduling cost")
                arms[name] = arm.chosen
                times[name] = arm.ns
                if name == "w8":
                    times["readout"] = arm.readout
                    paid = [tuple(map(int, cell.split(",")[5:])) for cell in row[5:]]
            zero = arms["zero"]
            results = {}
            for k in (4, 8):
                results[k] = tuple(
                    zip(
                        *(
                            proposal(m.count, h[:k], z)
                            for m, h, z in zip(menus, paid, zero, strict=True)
                        ),
                        strict=True,
                    )
                )
            full, items, outside = results[8]
            small, short, outside4 = results[4]
            require(full == arms["w8"], "proposed choices")
            values = [
                "E",
                *(f"{z},{x.gain},{x.risk}" for z, x in zip(zero, items, strict=True)),
            ]
            require(next(lines) == values, "posterior estimates")
            signature.update(("\t".join(values) + "\n").encode())
            masks = policy.policies(items, **controls, seed=seed)
            for i in range(len(RULES)):
                name = RULES[(index + i) % len(RULES)]
                mark, label, mask, ns = next(lines)
                require(
                    (mark, label, int(mask)) == ("M", name, masks[name])
                    and int(ns) >= 0,
                    "decision mask",
                )
                times[name] = int(ns)
                signature.update(f"{name}\t{mask}\n".encode())
            masks["w4"] = policy.mask(i for i, x in enumerate(short) if x.changed)
            masks["w4-shared"] = policy.optimize(short)
            actions = {}
            safe = {}
            for name, mask in masks.items():
                candidates, used = (small, short) if name in REPLAY else (full, items)
                actions[name] = tuple(
                    x if mask >> i & 1 else zero[i] for i, x in enumerate(candidates)
                )
                safe[name] = policy.survival(used, mask)
            require(
                all(
                    safe[name] >= policy.LIMIT
                    for name in ("equal", "greedy", "shared", "w4-shared")
                ),
                "risk limit",
            )
            predicted = {}
            for name in ("shared", "greedy", "price"):
                selected = [x for i, x in enumerate(items) if masks[name] >> i & 1]
                predicted[name] = (
                    sum(x.gain for x in selected),
                    sum(x.risk for x in selected),
                )
            require(
                predicted["shared"][0] >= predicted["greedy"][0], "nonoptimal subset"
            )
            require(
                90_000 * (predicted["shared"][0] - predicted["price"][0])
                <= 850
                * controls["price"]
                * (predicted["shared"][1] - predicted["price"][1]),
                "price optimality",
            )
            truth = tuple(x.root.truth for x in menus)
            yield Pool(
                panel,
                index,
                {"stable": truth, "drift": drift(truth, seed)},
                actions,
                safe,
                times,
                (sum(outside), sum(outside4)),
                predicted,
            )
        require(next(lines, None) is None, "unexpected trailing records")
