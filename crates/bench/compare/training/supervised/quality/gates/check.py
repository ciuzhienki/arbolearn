"""Check both saved ReLU probes against the original panel without starting workers."""

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import review
from review import mismatch, require, sha

PANEL = "e9f9d2867ca60b699ce5cda3f271e6a12d1488f560ed49cd1f51649739662b02"
PROBE = "892c78a434369a2497c9ada9ed2d7ead083059f421ae296b44f230582121e5b9"
SWITCHES = "ff33d058cb3fb9d64b40ec77d7f7e579644bb66b475e6f9e9e503df80abee9b2"
N, D, H, C = review.SHAPES["wide"]
PARAMS = (D + 1) * H + (H + 1) * C
SIZES = {"scores": 512 * C, "params": PARAMS, "losses": 129}


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def finite(value):
    return type(value) is float and math.isfinite(value)


def check_step(record, source, switches):
    first = record.get("first_param")
    if "first_param" in record:
        require(integer(first, 1, 129), "invalid first parameter failure")
    for key in review.POINTS:
        failed = source["gap"][key]["params"]["first"] is not None
        if failed:
            require(first is not None and first <= int(key), "missed parameter failure")
        elif first == int(key):
            raise ValueError("parameter failure at a passing checkpoint")

    if "gate" not in record:
        require("perturbed" not in record, "unexpected intervention")
        return
    g = record["gate"]
    s = g["step"]
    require(
        integer(s, 1, 129)
        and integer(g["row"], 0, N - 1)
        and integer(g["unit"], 0, H - 1)
        and integer(g["argmax"], 0, PARAMS - 1)
        and integer(g["count"], 1, N * H),
        "invalid location or count",
    )
    x, y = g["rust_z"], g["jax_z"]
    require(finite(x) and finite(y), "invalid f64 reconstruction")
    if switches:
        a, b = g.get("rust_active"), g.get("jax_active")
        require(type(a) is bool and type(b) is bool and a != b, "invalid f32 switches")
    else:
        require((x > 0) != (y > 0), "same f64 gate")
    for k in ("before", "after", "intervention"):
        require(finite(g[k]) and g[k] >= 0, "invalid parameter gap")
    for n, k in ((s - 1, "before"), (s, "after")):
        if n == first:
            require(g[k] > 5e-6, "parameter gap below absolute tolerance")
        if str(n) in review.POINTS:
            saved = source["gap"][str(n)]["params"]
            require(g[k] == saved["max_abs"], "different parameter maximum")
            bad = saved["first"]
            if k == "after" and bad and bad["index"] == g["argmax"]:
                require(g[k] == bad["abs_difference"], "wrong peak index")
    require("perturbed" in record, "missing intervention")
    check_trial(record["perturbed"], source, g)


def check_trial(trial, source, gate):
    s = gate["step"]
    gap = trial["gap"]
    require(gap.keys() == SIZES.keys(), "unexpected checks")
    failed = {k: mismatch(gap[k], size) for k, size in SIZES.items()}
    require(trial["close"] is (not any(failed.values())), "wrong verdict")
    loss = failed["losses"]
    if loss:
        require(loss["step"] == loss["index"] + 1 and loss["repeat"] == 0, "wrong loss")
    old = source["gap"]["129"]["losses"]
    for witness in (loss, old["first"]):
        if witness and witness["step"] <= s:
            require(loss == old["first"], "loss changed before the intervention")
    if s == 129:
        require(gap["losses"] == old, "losses changed on the last step")
        require(gap["params"]["max_abs"] == gate["intervention"], "wrong final gap")

    q, labels = trial["quality"], trial["disagreements"]
    require(all(finite(v) for v in q.values()), "invalid metric")
    if source["case"].startswith("ce"):
        burn = source["quality"]["129"]["rust"]["accuracy"]
        require(
            q["ce"] >= 0
            and q["accuracy"] * 512 in range(513)
            and integer(labels, 0, 512)
            and abs(q["accuracy"] - burn) * 512 <= labels,
            "inconsistent classification",
        )
    else:
        require(labels is None and 0 <= q["mae"] <= q["rmse"], "invalid regression")


def verify(payload, panel, *, switches=False):
    sources = review.verify(panel)
    records = iter(map(json.loads, payload.splitlines()))
    groups = {}
    for case, rows in sources.items():
        if "-wide" not in case:
            continue
        pairs = groups[case] = []
        for source in rows:
            r = next(records, None)
            require(
                r and all(r[k] == source[k] for k in ("case", "seed", "fixture")),
                f"missing or different fixture for {case} seed {source['seed']}",
            )
            require(not source.get("initial_failures"), "check initial losses")
            check_step(r, source, switches)
            pairs.append((r, source))
    require(not list(records), "extra records")
    return groups


def counts(case, pairs):
    flips = [(r, b) for r, b in pairs if "gate" in r]
    steps = [r["gate"]["step"] for r, _ in flips]
    controls = sum(len({s - 1, s, 129}) for s in steps)
    missed = sum("gate" not in r and not b["at_129"] for r, b in pairs)
    changes = [(b["at_129"], r["perturbed"]["close"]) for r, b in flips]
    outcomes = [(False, True), (False, False), (True, False), (True, True)]
    cells = [case, len(flips), len(pairs) - len(flips), missed, controls]
    cells.extend(changes.count(pair) for pair in outcomes)
    return "| " + " | ".join(map(str, cells)) + " |"


def status(gap):
    return "".join(k[0].upper() for k in SIZES if gap[k]["first"]) or "OK"


def detail(r, source):
    g = r.get("gate", {})
    end = status(source["gap"]["129"])
    metrics = ["-", "-", "-"]
    if g:
        x = r["perturbed"]
        end += " → " + status(x["gap"])
        old = source["quality"]["129"]["jax"]
        ce = "ce" in old
        for i, key in enumerate(("ce", "accuracy") if ce else ("rmse", "mae")):
            metrics[i] = f"{x['quality'][key] - old[key]:+.4g}"
        if ce:
            metrics[2] = f"{source['disagreements']} → {x['disagreements']}"
    cells = [r["case"], r["seed"], g.get("step", "-"), r.get("first_param", "-")]
    for key in ("before", "after", "intervention"):
        cells.append(f"{g[key]:.3g}" if g else "-")
    return "| " + " | ".join(map(str, [*cells, end, *metrics])) + " |"


def summary(groups):
    pairs = [pair for rows in groups.values() for pair in rows]
    yield "| Case | Flips | No Flip | Missed Failures | No-Op Checks | F → P | F → F | P → F | P → P |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for case, rows in groups.items():
        yield counts(case, rows)
    yield counts("Total", pairs)
    yield ""


def tables(groups):
    yield from summary(groups)
    yield "| Case | Seed | Sign | Param | Before | After | Flip | At 129 | ΔCE or ΔRMSE | ΔAccuracy or ΔMAE | Labels |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |"
    for rows in groups.values():
        for r, source in rows:
            if "gate" in r or not source["at_129"]:
                yield detail(r, source)


def location(gate):
    if not gate:
        return "-"
    return f"{gate['step']} / {gate['row']} / {gate['unit']}"


def result(record):
    return status(record["perturbed"]["gap"]) if "gate" in record else "-"


def comparison(first, second):
    yield from summary(second)
    yield "| Case | Seed | Param | Float64 Location | Float32 Location | Original | Float64 Flip | Float32 Flip |"
    yield "| --- | ---: | ---: | --- | --- | --- | --- | --- |"
    for case, rows in second.items():
        for (r, source), (old, _) in zip(rows, first[case], strict=True):
            first_param = r.get("first_param")
            require(first_param == old.get("first_param"), "changed trajectory")
            a, b = old.get("gate"), r.get("gate")
            if location(a) == location(b):
                common = r.copy()
                if b:
                    common["gate"] = b.copy()
                    del common["gate"]["rust_active"], common["gate"]["jax_active"]
                require(old == common, "same location produced different records")
                continue
            if b and (not a or b["step"] < a["step"]):
                require(
                    (b["rust_z"] > 0) == (b["jax_z"] > 0),
                    "earlier f64 difference missing from first replay",
                )
            baseline = status(source["gap"]["129"])
            yield (
                f"| {case} | {r['seed']} | {first_param or '-'} | {location(a)} | "
                f"{location(b)} | {baseline} | {result(old)} | {result(r)} |"
            )


def document(path, text, digest):
    doc = (HERE / path).read_text()
    expected = [row for row in text.splitlines() if row]
    actual = [row for row in doc.splitlines() if row.startswith("|")]
    require(actual == expected and digest in doc and PANEL in doc, f"stale {path}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="compare a complete f64 replay")
    cli.add_argument("--raw-switches", type=Path, help="compare a --switches replay")
    cli.add_argument("--readme", action="store_true", help="check the published tables")
    args = cli.parse_args()
    panel = (HERE.parent / "seeds.jsonl").read_bytes()
    payload = (HERE / "first.jsonl").read_bytes()
    switches = (HERE / "switches.jsonl").read_bytes()
    require(sha(panel) == PANEL, "different original panel")
    first = verify(payload, panel)
    second = verify(switches, panel, switches=True)
    text = "\n".join(tables(first))
    changes = "\n".join(comparison(first, second))
    require(sha(payload) == PROBE, "different probe records")
    require(sha(switches) == SWITCHES, "different switch records")
    if args.raw:
        require(payload == args.raw.read_bytes(), "different replay")
    if args.raw_switches:
        require(switches == args.raw_switches.read_bytes(), "different switches replay")
    if args.readme:
        document("README.md", text, PROBE)
        document("switches.md", changes, SWITCHES)
    print(text, changes, sep="\n\n")


if __name__ == "__main__":
    main()
