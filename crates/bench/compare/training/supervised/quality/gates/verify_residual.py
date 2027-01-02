"""Compare the archived full-mask replay with the original and single-flip runs."""

import argparse
import json
import math
import re
from pathlib import Path

import check
import verify_backward as backward
from check import HERE, integer, require, review, sha

ARCHIVE = "55fe608b324bdc6e63c694db6660d7eaa9193d29060099c504d152f8c35713ca"
PROTOCOL = "fdba6347e6e0abd9f5e838b3636679f4fa3ef4a615fd60ed00a0629735681f76"
TERMS = ("representation", "output_weight", "output_bias")


def split(row):
    witness = row["gap"]["scores"]["first"]
    require(("decomposition" in row) == bool(witness), "missing or unexpected split")
    if not witness:
        return
    d = row["decomposition"]
    require(d["index"] == witness["index"], "different output")
    require(d["observed"] == witness["actual"] - witness["reference"], "wrong sign")
    require(check.finite(d["tolerance"]) and d["tolerance"] >= 5e-6, "invalid limit")
    gap = math.fsum(d[k] for k in TERMS)
    require(abs(gap - d["f64"]) < 1e-12, "incorrect f64 split")
    require(abs(gap + d["inference"] - d["observed"]) < 1e-12, "incorrect f32 split")


def compare(row, prior, source):
    require(
        all(row[k] == prior[k] for k in ("case", "seed", "fixture")),
        "different input",
    )
    if "invalid_observer" in row:
        raise ValueError(f"{row['case']} {row['seed']} {row['invalid_observer']}")
    edits = row["edits"]
    require(isinstance(edits, list), "invalid edits")
    require(bool(edits) == bool(prior["changes"]), "wrong trigger")
    previous = 0
    for step, count, i, j in edits:
        require(
            integer(step, previous + 1, 129)
            and integer(i, 0, check.N - 1)
            and integer(j, 0, check.H - 1)
            and integer(count, 1, (check.N - i) * check.H - j),
            "invalid edit position or count",
        )
        previous = step
    first = edits[0][0] if edits else 130
    close = row["close"]
    require(set(close) == set(review.POINTS), "missing or extra checkpoint")
    for key, passed in close.items():
        require(type(passed) is bool, "invalid verdict")
        if int(key) < first:
            expected = check.status(source["gap"][key]) == "OK"
            require(passed == expected, "changed prefix")
    require(re.fullmatch("[0-9a-f]{64}", row["state_sha256"]), "invalid state digest")
    if edits:
        gate = prior["gate"]
        position = [gate[k] for k in ("step", "count", "row", "unit")]
        require(edits[0] == position, "different first edit")
        check.check_trial(dict(row, close=close["129"]), source, gate)
        if len(edits) == 1 and edits[0][1] == 1:
            trial = prior["perturbed"]
            require(close["129"] == trial["close"], "different single-flip outcome")
            for k in ("gap", "quality", "disagreements"):
                require(row[k] == trial[k], f"different single-flip {k}")
    else:
        require(row["state_sha256"] == prior["state_sha256"], "changed control state")
        require(row["gap"] == source["gap"]["129"], "changed control differences")
        require(row["quality"] == source["quality"]["129"]["jax"], "changed quality")
        require(row["disagreements"] == source["disagreements"], "changed labels")
    split(row)


def verify(payload, observed, plan):
    originals = check.verify(observed, plan, switches=True)
    rows = iter(map(json.loads, payload.splitlines()))
    groups = {}
    for case, pairs in originals.items():
        groups[case] = []
        for prior, source in pairs:
            backward.mask_check(prior)
            row = next(rows, None)
            require(row is not None, "missing replay")
            compare(row, prior, source)
            groups[case].append((row, prior, source))
    require(not list(rows), "extra replays")
    return groups


def counts(name, rows):
    original = sum(not s["at_129"] for _, _, s in rows)
    once = sum(not p.get("perturbed", {}).get("close", s["at_129"]) for _, p, s in rows)
    full = sum(not r["close"]["129"] for r, _, _ in rows)
    before = sum(n for _, p, _ in rows for _, n in p["changes"])
    after = sum(n for r, _, _ in rows for _, n, _, _ in r["edits"])
    edited = sum(bool(r["edits"]) for r, _, _ in rows)
    cells = (name, len(rows), original, once, full, edited, before, after)
    return "| " + " | ".join(map(str, cells)) + " |"


def tables(groups):
    rows = [triple for group in groups.values() for triple in group]
    yield "| Case | Seed | Index | Hidden | Weights | Bias | Float64 Gap | Float64 Limit | Evaluation | Float32 Gap | Float32 Limit | Float64 Check |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    for row, _, _ in rows:
        if d := row.get("decomposition"):
            fields = (*TERMS, "f64", "tolerance", "inference", "observed")
            values = [d[k] for k in fields]
            values.append(row["gap"]["scores"]["first"]["tolerance"])
            cells = " | ".join(f"{v * 1e6:.7f}" for v in values)
            result = "Fail" if abs(d["f64"]) > d["tolerance"] else "Pass"
            yield f"| {row['case']} | {row['seed']} | {d['index']} | {cells} | {result} |"
    yield ""
    yield "| Case | Pairs | Original | One Flip | Full Sequence | Edited Pairs | Original Bits | Edited Bits |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for name, group in groups.items():
        yield counts(name, group)
    yield counts("Total", rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", nargs="+", type=Path, help="full replay in panel order")
    cli.add_argument("--pilot", type=Path, help="compare the ce-wide seed 410 pilot")
    cli.add_argument("--readme", action="store_true", help="check residual.md")
    args = cli.parse_args()
    payload = (HERE / "residual.jsonl").read_bytes()
    observed = (HERE / "backward.jsonl").read_bytes()
    plan = (HERE.parent / "plan" / "seeds.jsonl").read_bytes()
    require(sha(observed) == backward.ARCHIVE, "wrong backward archive")
    require(sha(plan) == backward.PLAN, "wrong plan archive")
    protocol = (HERE / "residual-protocol.md").read_bytes()
    require(sha(protocol) == PROTOCOL, "wrong protocol")
    text = "\n".join(tables(verify(payload, observed, plan)))
    require(sha(payload) == ARCHIVE, "changed replay")
    if args.raw:
        replay = b"".join(p.read_bytes() for p in args.raw)
        require(replay == payload, "different replay")
    if args.pilot:
        i = review.SEEDS.index(410)
        require(args.pilot.read_bytes() == payload.splitlines(True)[i], "wrong pilot")
    if args.readme:
        doc = (HERE / "residual.md").read_text()
        require(ARCHIVE in doc and PROTOCOL in doc, "stale hashes")
        expected = [s for s in text.splitlines() if s]
        actual = [s for s in doc.splitlines() if s.startswith("|")]
        require(actual == expected, "stale tables")
    print(text)


if __name__ == "__main__":
    main()
