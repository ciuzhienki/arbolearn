"""Check the archived backward observations without loading JAX or starting workers."""

import argparse
import json
import re
from pathlib import Path

import check
from check import HERE, integer, require, review, sha

ARCHIVE = "cd4da6f681bbce5e61a8d2c64cd39058802f4e60a31737813cc468f02ad21fac"
PLAN = "4b5c6106fa83c45b16b0bc0e16ac55a37e2795c2827370ed2bf1ecf8a5c66a62"
PROTOCOL = "3b28f236694134c759d35be914df99586fffcbecfaef77c770d39b42ffd3c7e6"


def mask_check(row):
    digests = row["masks_sha256"]
    require(isinstance(digests, list) and len(digests) == 2, "expected two mask hashes")
    for digest in [row["state_sha256"], *digests]:
        require(
            isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
            "bad trace digest",
        )
    changes = row["changes"]
    require(isinstance(changes, list), "missing change list")
    require(bool(changes) == (digests[0] != digests[1]), "inconsistent mask hashes")
    require(bool(changes) == ("gate" in row), "trigger disagrees with masks")
    previous = 0
    for step, count in changes:
        require(integer(step, previous + 1, 129), "mask steps out of order")
        require(integer(count, 1, check.N * check.H), "invalid mask count")
        previous = step
    if changes:
        g = row["gate"]
        require(changes[0] == [g["step"], g["count"]], "wrong first mask difference")
        index = g["row"] * check.H + g["unit"]
        require(g["count"] <= check.N * check.H - index, "impossible first coordinate")


def same_summary(a, b):
    """The two Rust workers can report different training losses."""
    require(a["quality"] == b["quality"], "different held-out metrics")
    require(a["disagreements"] == b["disagreements"], "different label counts")
    x, y = a["gap"], b["gap"]
    for key in ("scores", "params"):
        if "close" in a:
            require(x[key] == y[key], f"different intervention {key}")
            continue
        for n in review.POINTS:
            require(x[n][key] == y[n][key], f"different {key} at {n}")


def verify(payload, plan, prior, ordinary):
    for row in map(json.loads, payload.splitlines()):
        if "invalid_observer" in row:
            raise ValueError(f"{row['case']} {row['seed']} {row['invalid_observer']}")
    groups = check.verify(payload, plan, switches=True)
    history = check.verify(prior, ordinary, switches=True)
    rust_masks = {}
    for case, pairs in groups.items():
        for (r, base), (old, source) in zip(pairs, history[case], strict=True):
            mask_check(r)
            digest = r["masks_sha256"][0]
            key = (case.removesuffix("-powi"), r["seed"])
            require(rust_masks.setdefault(key, digest) == digest, "changed Rust masks")
            require(r["fixture"] == old["fixture"], "different fixtures")
            require(
                base["worker_sha256"]["jax"] == source["worker_sha256"]["jax"],
                "different JAX results",
            )
            for k in ("through_33", "at_129"):
                require(base[k] == source[k], f"different baseline {k}")
            same_summary(base, source)
            for k in ("gate", "first_param"):
                require(r.get(k) == old.get(k), f"different {k} from forward probe")
            if "gate" in r:
                x, y = r["perturbed"], old["perturbed"]
                same_summary(x, y)
                require(x["close"] == y["close"], "different intervention outcome")
    return groups


def totals(case, pairs):
    changed = [r["changes"] for r, _ in pairs]
    flips = [(p["at_129"], r["perturbed"]["close"]) for r, p in pairs if r["changes"]]
    kept = [p["at_129"] for r, p in pairs if not r["changes"]]
    cells = [case, sum(map(len, changed)), sum(n for rows in changed for _, n in rows)]
    cells.extend([kept.count(True), kept.count(False)])
    outcomes = [(False, True), (False, False), (True, False), (True, True)]
    cells.extend(flips.count(pair) for pair in outcomes)
    return "| " + " | ".join(map(str, cells)) + " |"


def tables(groups):
    pairs = [pair for rows in groups.values() for pair in rows]
    yield "| Case | Updates | Bits | No Flip, Pass | No Flip, Fail | F → P | F → F | P → F | P → P |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for case, rows in groups.items():
        yield totals(case, rows)
    yield totals("Total", pairs)
    yield ""
    yield "| Case | Seed | First Two Updates | Updates | Bits | Checks | Scores | Parameters | Losses |"
    yield "| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |"
    for r, source in pairs:
        gap = source["gap"]["129"]
        final = r["perturbed"]["gap"] if "gate" in r else gap
        if check.status(final) == "OK":
            continue
        steps = ", ".join(str(n) for n, _ in r["changes"][:2]) or "-"
        bits = sum(count for _, count in r["changes"])
        status = check.status(gap)
        if "gate" in r:
            status += " → " + check.status(final)
        peaks = " | ".join(f"{final[k]['max_abs']:.7g}" for k in check.SIZES)
        yield (
            f"| {r['case']} | {r['seed']} | {steps} | {len(r['changes'])} | "
            f"{bits} | {status} | {peaks} |"
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", nargs="+", type=Path, help="complete replay in panel order")
    cli.add_argument("--pilot", type=Path, help="compare the single ce-wide seed 41 run")
    cli.add_argument("--readme", action="store_true", help="verify backward.md")
    args = cli.parse_args()
    payload = (HERE / "backward.jsonl").read_bytes()
    plan = (HERE.parent / "plan" / "seeds.jsonl").read_bytes()
    prior = (HERE / "switches.jsonl").read_bytes()
    ordinary = (HERE.parent / "seeds.jsonl").read_bytes()
    require(sha(plan) == PLAN and sha(ordinary) == check.PANEL, "different quality panel")
    require(sha(prior) == check.SWITCHES, "different forward comparison")
    protocol = (HERE / "backward-protocol.md").read_bytes()
    require(sha(protocol) == PROTOCOL, "different protocol")
    text = "\n".join(tables(verify(payload, plan, prior, ordinary)))
    require(sha(payload) == ARCHIVE, "different observations")
    if args.raw:
        require(b"".join(p.read_bytes() for p in args.raw) == payload, "different replay")
    if args.pilot:
        require(args.pilot.read_bytes() == payload.splitlines(True)[0], "different pilot")
    if args.readme:
        doc = (HERE / "backward.md").read_text()
        require(all(h in doc for h in (ARCHIVE, PLAN, PROTOCOL)), "stale digest")
        expected = [s for s in text.splitlines() if s]
        actual = [s for s in doc.splitlines() if s.startswith("|")]
        require(actual == expected, "stale tables")
    print(text)


if __name__ == "__main__":
    main()
