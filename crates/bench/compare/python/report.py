"""Rebuild the paired benchmark estimates from the recorded observations.

Uses the standard library only. No benchmark is timed during this step.
"""

import argparse
import hashlib
import json
import math
import statistics as stats
from pathlib import Path

import common
import trials
from panel_check import PLAYERS, checked_rows, compare_moves, require

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "crates/bench/compare/data"
RAW = ("arm64.json", "x86-64.json", "strength.json", "policies.json", "audit.json")
BASE = "mcts-zxqfl"
WIDTHS = (64, 4096, 65536)
VISITS = (4, 64)
WIDE = ("sampled", "widen", "graph", "mctrust", "zxqfl")
PEER = {"schema", "binary", "architecture", "python", "open_spiel", "numpy"}
FIELDS = {
    "strength.json": PEER | {"budgets", "empties", "rows", "seed", "workers"},
    "policies.json": PEER
    | {"first_seed", "tests", "goof_uniform", "kuhn_cfr_plus", "nim"},
    "audit.json": {"schema", "open_spiel", "stride", "values"},
    "build.json": {
        "schema",
        "models",
        "base",
        "dirty",
        "rustc",
        "source_sha256",
        "arm_panel_sha256",
        "lock_sha256",
        "packages",
        "observations_sha256",
    },
}


def check_fields(name, data):
    require(
        isinstance(data, dict) and set(data) == FIELDS[name],
        f"unexpected fields in {name}",
    )


def median_band(values):
    """Central order statistics for 16 blocks, rank 4 through rank 13."""
    ranked = sorted(values)
    require(
        len(ranked) == 16 and all(map(math.isfinite, ranked)), "need 16 finite blocks"
    )
    return [stats.median(ranked), ranked[3], ranked[-4]]


def validate_run(row, data, seed):
    require(
        set(row)
        == {
            "library",
            "reuse",
            "workers",
            "games",
            "budget",
            "seed",
            "seconds",
            "games_per_second",
            "decisions_per_second",
            "decisions",
            "forced",
            "draws",
            "p50_ms",
            "p95_ms",
        },
        "unexpected trial metadata",
    )
    for key in ("workers", "games", "budget"):
        require(row[key] == data[key] > 0, f"mixed {key}")
    require(row["seed"] == seed, "unpaired seed")
    require(row["decisions"] > 0 and row["forced"] >= 0, "invalid counts")
    require(0 <= row["draws"] <= row["games"], "invalid draw count")
    require(
        0 < row["p50_ms"] <= row["p95_ms"] <= row["seconds"] * 1000, "invalid times"
    )
    for key in ("games", "decisions"):
        rate = row[key + "_per_second"]
        require(
            math.isclose(rate, row[key] / row["seconds"]), "inconsistent throughput"
        )


def timing(data):
    require(data["schema"] == 2, "use the public host format")
    require(
        data["kernel"] is None
        or data["kernel"] == trials.kernel_version(data["kernel"]),
        "unexpected kernel suffix",
    )
    pressure = data["pressure"]
    require(
        pressure is None
        or (
            set(pressure) == set(trials.EVENTS)
            and all(type(v) is int and v >= 0 for v in pressure.values())
        ),
        "invalid pressure deltas",
    )
    blocks = []
    for i, (block, order) in enumerate(
        zip(data["blocks"], trials.schedule(), strict=True)
    ):
        seed = trials.SEED + 10000 * i
        require(set(block) == {"seed", "runs"}, "unexpected block metadata")
        require(block["seed"] == seed, "unexpected opening seed")
        runs = {}
        for row, name in zip(block["runs"], order, strict=True):
            require(
                row["library"] == name.split("+")[0] and row["reuse"] is ("+" in name),
                "unexpected order or configuration",
            )
            validate_run(row, data, seed)
            runs[name] = row
        blocks.append(runs)
    estimates = []
    for name in trials.CONFIGS:
        base = name.split("+")[0] if "+" in name else BASE
        samples = [b[name] for b in blocks]
        ratios = [
            b[name]["games_per_second"] / b[base]["games_per_second"] for b in blocks
        ]
        estimates.append(
            {
                "name": name,
                "rate": median_band(r["games_per_second"] for r in samples),
                "paired": median_band(ratios),
                "p50": stats.median(r["p50_ms"] for r in samples),
                "p95": stats.median(r["p95_ms"] for r in samples),
                "decisions_per_second": stats.median(
                    r["decisions_per_second"] for r in samples
                ),
                "decisions": sum(r["decisions"] for r in samples),
                "rounds": [r["games_per_second"] for r in samples],
            }
        )
    keys = [(engine, n, k) for engine in WIDE for n in WIDTHS for k in VISITS]
    require([tuple(r[:3]) for r in data["wide"]] == keys, "incomplete wide grid")
    for _, _, _, generated, peak in data["wide"]:
        require(generated > 0 and peak > 0, "invalid root measurement")
    fields = (
        "architecture",
        "kernel",
        "workers",
        "games",
        "budget",
        "wide",
        "pressure",
    )
    require(
        set(data) == {*fields, "schema", "python", "binary", "wide_binary", "blocks"},
        "unexpected host metadata",
    )
    result = {key: data[key] for key in fields}
    return dict(result, estimates=estimates)


def exact_p(plus, minus):
    """Two-sided exact McNemar test conditional on the number of pairs that disagree."""
    n = plus + minus
    tail = sum(math.comb(n, k) for k in range(min(plus, minus) + 1))
    return min(1.0, 2 * tail / (1 << n))


def holm(rows):
    """Adjust all contrasts against OpenSpiel across all three budgets together."""
    tests = [r for r in rows if r["name"] != "open_spiel"]
    adjusted = 0.0
    for rank, row in enumerate(sorted(tests, key=lambda r: r["p"])):
        adjusted = min(1.0, max(adjusted, row["p"] * (len(tests) - rank)))
        row["holm"] = adjusted


def grade(panel):
    """One paired unit is a position, never a move, visit, or budget."""
    rows = checked_rows(panel, PLAYERS)
    cases = []
    for row in rows:
        scores = dict(row["position"]["values"])
        best = max(scores.values())
        cases.append(
            {
                name: [scores[m] == best for m in actions]
                for name, actions in row["choices"].items()
            }
        )
    results = []
    for i, budget in enumerate(panel["budgets"]):
        for name in PLAYERS:
            hits = sum(c[name][i] for c in cases)
            p, (lo, hi) = common.wilson(hits, len(rows))
            plus = sum(c[name][i] and not c["open_spiel"][i] for c in cases)
            minus = sum(not c[name][i] and c["open_spiel"][i] for c in cases)
            results.append(
                {
                    "name": name,
                    "budget": budget,
                    "hits": hits,
                    "rate": [100 * x for x in (p, lo, hi)],
                    "plus": plus,
                    "minus": minus,
                    "p": exact_p(plus, minus) if name != "open_spiel" else None,
                }
            )
    holm(results)
    return {"positions": len(rows), "empties": panel["empties"], "scores": results}


def policies(data):
    expected = {
        *(("kuhn", p, b) for p in ("sampled", "open_spiel") for b in (128, 1024)),
        *(
            (g, "sampled", b)
            for g in ("matrix_rps", "matrix_brps")
            for b in (256, 4096, 16384)
        ),
        *(("goofspiel", "sampled", b) for b in (256, 4096)),
    }
    rows = []
    for row in data["tests"]:
        key = (row["game"], row["player"], row["budget"])
        require(key in expected, "unexpected or repeated policy test")
        expected.remove(key)
        scores = row["scores"]
        n = len(scores)
        require(
            n == (32 if row["game"] == "goofspiel" else 128)
            and all(math.isfinite(x) and x >= 0 for x in scores),
            "policy sample",
        )
        rows.append(
            {
                "game": row["game"],
                "player": row["player"],
                "budget": row["budget"],
                "n": n,
                "mean": stats.mean(scores),
                "half": 1.96 * stats.stdev(scores) / math.sqrt(n),
            }
        )
    require(not expected, "missing policy test")
    require(
        [r[:2] for r in data["nim"]] == [[n, k] for n in WIDTHS for k in VISITS],
        "missing Nim inspection",
    )
    return {
        "samples": rows,
        "nim": data["nim"],
        "goof_uniform": data["goof_uniform"],
        "kuhn_cfr_plus": data["kuhn_cfr_plus"],
    }


def replica_hash(panel):
    """The ARM panel stdout is recoverable without duplicating 1,600 histories."""
    rows = [
        {
            "choices": {name: r["choices"][name] for name in trials.FRESH},
            "position": r["position"],
            "seed": r["seed"],
        }
        for r in panel["rows"]
    ]
    raw = {k: panel[k] for k in ("seed", "budgets", "empties")}
    raw["rows"] = rows
    encoded = json.dumps(raw, sort_keys=True, separators=(",", ":")) + "\n"
    return hashlib.sha256(encoded.encode()).hexdigest()


def audit_labels(panel, audit):
    require(
        audit["stride"] == 25 and audit["open_spiel"] == panel["open_spiel"],
        "audit protocol",
    )
    checks = panel["rows"][:: audit["stride"]]
    for position, independent in zip(checks, audit["values"], strict=True):
        require(
            sorted(position["position"]["values"]) == sorted(independent),
            "oracle disagreement",
        )
    return {"audited": len(checks), "actions": sum(map(len, audit["values"]))}


def report(directory):
    def read(filename, schema=1):
        data = json.loads((directory / filename).read_text())
        if filename in FIELDS:
            check_fields(filename, data)
        require(data["schema"] == schema, f"unexpected schema for {filename}")
        return data

    arm, x86 = read("arm64.json", 2), read("x86-64.json", 2)
    panel, games = read("strength.json"), read("policies.json")
    meta = read("build.json", 2)
    require(set(meta["observations_sha256"]) == set(RAW), "incomplete manifest")
    for name, digest in meta["observations_sha256"].items():
        require(trials.sha(directory / name) == digest, f"checksum mismatch for {name}")
    require(
        all(arm[k] == x86[k] for k in ("games", "workers", "budget")),
        "host protocol mismatch",
    )
    require(panel["binary"] == x86["binary"], "different x86 builds")
    require(panel["open_spiel"] == games["open_spiel"], "mixed OpenSpiel versions")
    require(
        arm["architecture"] == "aarch64" and x86["architecture"] == "x86_64",
        "unexpected architecture",
    )
    require(replica_hash(panel) == meta["arm_panel_sha256"], "cross-host mismatch")
    return {
        "schema": 2,
        "source": meta["source_sha256"],
        "rustc": meta["rustc"],
        "hosts": [timing(arm), timing(x86)],
        "models": meta["models"],
        "strength": {**grade(panel), **audit_labels(panel, read("audit.json"))},
        "policies": policies(games),
        "open_spiel": panel["open_spiel"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir",
        type=Path,
        default=DATA,
        help="observations in crates/bench/compare/data by default",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify study.json or require identical moves",
    )
    parser.add_argument(
        "--compare-moves",
        type=Path,
        nargs=2,
        metavar=("BEFORE", "AFTER"),
        help="compare two panel outputs or strength.json files, add --check to fail on any changed move",
    )
    args = parser.parse_args()
    if args.compare_moves:
        result = compare_moves(*(json.loads(p.read_text()) for p in args.compare_moves))
        print(json.dumps(result, allow_nan=False, indent=2))
        if args.check and result["changed"]:
            raise SystemExit(1)
        return
    result = report(args.dir)
    if args.check:
        require(
            result == json.loads((args.dir / "study.json").read_text()),
            "stale study.json",
        )
    else:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
