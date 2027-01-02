# usage: python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]
"""Check the complete series and reconstruct timing, work, and failure summaries."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import median

import build
from model import ARMS, CASES, CONTROLS, CUTS, STEPS, require
from panel import PANELS, choose, digest, read, seeds

HERE = Path(__file__).resolve().parent
USAGE = "python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]"
MARGIN = Fraction(21, 20)
HARM = Fraction(5, 4)
N = 72
RANK = 23
FAMILY = 30


def bound(rank):
    return Fraction(2 * FAMILY * sum(math.comb(N, i) for i in range(rank)), 2**N)


def render(rows):
    def cell(x):
        return f"{float(x):.8f}" if isinstance(x, Fraction) else str(x)

    lines = ["\t".join(rows[0])]
    for row in rows:
        require(tuple(row) == tuple(rows[0]), "summary columns")
        lines.append("\t".join(map(cell, row.values())))
    return "\n".join(lines) + "\n"


def times(row):
    return {t["arm"]: t for t in row["timings"]}


def estimates(rows, ref, arm):
    pairs = []
    for row in rows:
        by_arm = times(row)
        before = list(by_arm).index(ref) < list(by_arm).index(arm)
        pairs.append((Fraction(by_arm[ref]["elapsed"], by_arm[arm]["elapsed"]), before))
    ratios = [v for v, _ in pairs]
    ordered = sorted(ratios)
    require(
        len(ordered) == N and sum(flag for _, flag in pairs) == N // 2, "paired order"
    )
    require(bound(RANK) <= Fraction(1, 20) < bound(RANK + 1), "sign ranks")
    return {
        "ratio": median(ratios),
        "low": ordered[RANK - 1],
        "high": ordered[-RANK],
        "a": median(ratios[: N // 2]),
        "b": median(ratios[N // 2 :]),
        "ref_first": median(v for v, flag in pairs if flag),
        "ref_last": median(v for v, flag in pairs if not flag),
        "slower": sum(v < 1 for v in ratios),
        "severe": sum(v < 1 / HARM for v in ratios),
        "reverse": sum(v > HARM for v in ratios),
        "worst": ordered[0],
        "best": ordered[-1],
    }


def noise(rows, control, clock):
    minimum = min(
        t["elapsed"] for row in rows for t in row["timings"] if t["arm"] != "resume"
    )
    tick = max(clock, max(r["process"]["median_tick_ns"] for r in rows))
    order = control["ref_first"] / control["ref_last"]
    quiet = minimum >= max(1_000_000, 10_000 * tick) and all(
        1 / MARGIN <= x <= MARGIN
        for x in (order, *(control[k] for k in ("low", "high", "a", "b")))
    )
    return {
        "minimum_ns": minimum,
        "tick_ns": tick,
        "order_ratio": order,
        "max_spike": max(control["best"], 1 / control["worst"]),
        "spikes": control["severe"] + control["reverse"],
        "quiet": int(quiet),
    }


def result(stats, quiet):
    lower = min(stats[k] for k in ("low", "a", "b", "ref_first", "ref_last"))
    upper = max(stats[k] for k in ("high", "a", "b", "ref_first", "ref_last"))
    if not quiet:
        return "noise"
    if lower > MARGIN:
        return "faster"
    if upper < 1 / MARGIN:
        return "slower"
    if lower >= 1 / MARGIN and upper <= MARGIN:
        return "inside"
    return "unresolved"


def worst(rows, ref, arm):
    ranked = [
        (Fraction(t[ref]["elapsed"], t[arm]["elapsed"]), i, t)
        for i, t in enumerate(map(times, rows))
    ]
    _, i, trial = min(ranked)
    w = trial[arm]["work"]
    return {
        "panel": "a" if i < N // 2 else "b",
        "trial": i % (N // 2),
        "ref_ns": trial[ref]["elapsed"],
        "candidate_ns": trial[arm]["elapsed"],
        **{k: w[k] for k in ("skips", "probes", "misses", "indexed", "refreshes")},
    }


def cost(rows, arm):
    entries = []
    for row in rows:
        t = times(row)[arm]
        w = t["work"]
        entries.append(
            {
                "fit_ns": t["elapsed"],
                "pack_ns": t["packed"],
                "start_ns": t["ready"] - t["packed"],
                "lookup_ns": w["lookup_ns"],
                "restore_ns": w["restore_ns"],
                "update_ns": t["trained"]
                - t["ready"]
                - w["lookup_ns"]
                - w["restore_ns"],
                "export_ns": t["exported"] - t["trained"],
                "drop_ns": t["elapsed"] - t["exported"],
                **{
                    k: w[k]
                    for k in (
                        "guards",
                        "comparisons",
                        "skips",
                        "attempts",
                        "probes",
                        "discarded",
                        "misses",
                        "last",
                        "tables",
                        "indexed",
                        "refreshes",
                        "hidden",
                        "heads",
                    )
                },
                "cursor": STEPS - w["indexed"],
                "multiplies": 127 * (16 * w["hidden"] + w["heads"]),
                "target_comparisons": w["indexed"] - w["tables"],
                "unchanged_words": (w["indexed"] - w["refreshes"]) * 2671,
                "copied_words": w["refreshes"] * 2671,
            }
        )
    return {
        "workload": rows[0]["workload"],
        "arm": arm,
        **{key: median(e[key] for e in entries) for key in entries[0]},
        "peak_payload": max(times(r)[arm]["work"]["payload"] for r in rows),
        "total_fit_ns": sum(e["fit_ns"] for e in entries),
    }


def comparisons(panels, clock):
    winners = choose(panels)
    summary, costs, cases, controls = [], [], [], []
    for task in CASES:
        rows = [r for key in ("a", "b") for r in panels[key] if r["workload"] == task]
        control = estimates(rows, "cursor", "repeat")
        guard = noise(rows, control, clock)
        controls.append({"workload": task, **control, **guard})
        for ref in CONTROLS:
            stats = estimates(rows, ref, "guard")
            decision = result(stats, guard["quiet"])
            name = {"workload": task, "reference": ref, "candidate": "guard"}
            primary = int(winners[task] == ref)
            usable = (
                decision == "faster" and not stats["severe"] and not guard["spikes"]
            )
            summary.append(
                {
                    **name,
                    "selected": primary,
                    **stats,
                    "decision": decision,
                    "clear": int(usable),
                }
            )
            cases.append({**name, **worst(rows, ref, "guard")})
        costs.extend(cost(rows, a) for a in (*ARMS, "resume"))
    require(len(summary) + len(controls) == FAMILY, "comparison family")
    return {
        "summary.tsv": render(summary),
        "costs.tsv": render(costs),
        "cases.tsv": render(cases),
        "controls.tsv": render(controls),
    }


def selection(panels):
    choices = choose(panels)
    out = []
    for task in CASES:
        for arm in CONTROLS:
            samples = [
                [times(r)[arm]["elapsed"] for r in panels[k] if r["workload"] == task]
                for k in ("develop", "validation")
            ]
            out.append(
                {
                    "workload": task,
                    "arm": arm,
                    "develop_ns": median(samples[0]),
                    "validation_ns": median(samples[1]),
                    "selection_fit_ns": sum(map(sum, samples)),
                    "selected": int(arm == choices[task]),
                }
            )
    return render(out)


def totals(headers, panels):
    out = []
    for key, header in headers.items():
        rows = panels[key]
        boundaries = [
            entry[side]
            for entry in [header, *header["launches"]]
            for side in ("before", "after")
        ]
        times_all = [t for r in rows for t in r["timings"]]
        out.append(
            {
                "panel": key,
                "processes": len(header["launches"]),
                "fits": len(times_all),
                "restores": len(rows) * len(CUTS),
                "updates": len(times_all) * STEPS,
                "panel_ns": header["elapsed_ns"],
                "process_ns": sum(l["elapsed_ns"] for l in header["launches"]),
                "generate_ns": sum(r["process"]["generation"] for r in rows[::6]),
                "shared_ns": sum(r["common"] for r in rows),
                "check_ns": sum(r["check"] for r in rows),
                "fit_ns": sum(t["elapsed"] for t in times_all),
                "resume_fit_ns": sum(
                    t["elapsed"] for t in times_all if t["arm"] == "resume"
                ),
                "max_load": max(b["load"][0] for b in boundaries),
                "max_pressure": max(b["pressure_10s"] for b in boundaries),
                "max_tick_ns": max(r["process"]["median_tick_ns"] for r in rows),
            }
        )
    return render(out)


def metadata(folder, manifest, commitment):
    path = folder / "develop.attempt.json"
    require(path.is_file() and not path.is_symlink(), "missing initial attempt")
    registration = json.loads(path.read_bytes())
    cfg = registration["build"]
    expected = {
        "source": (HERE / "base.sha256").read_text().split()[0],
        "study": build.sha(manifest),
        "seeds": commitment,
        "collector": digest(HERE.parent / "collect.py"),
        "runner": digest(HERE / "runner.py"),
        "model": digest(HERE / "model.py"),
        "validator": digest(HERE / "panel.py"),
        "sampler": digest(HERE.parent / "replay.py"),
    }
    require(all(cfg[k] == v for k, v in expected.items()), "build identity")
    return registration["host"], cfg


def run(folder, sources=False):
    manifest = build.registered() if sources else build.inventory()
    require(manifest == (HERE / "source.sha256").read_bytes(), "study source identity")
    commitment = (HERE / "seeds.sha256").read_text().split()[0]
    values = seeds(HERE / "seeds.txt", commitment)
    host, cfg = metadata(folder, manifest, commitment)
    headers, panels, *_ = read(folder, PANELS, host, cfg, values)
    return {
        "records.sha256": "".join(
            f"{digest(x)}  {x.name}\n" for x in sorted(folder.iterdir())
        ),
        **comparisons(panels, host["clock_ns"]),
        "selection.tsv": selection(panels),
        "checks.tsv": totals(headers, panels),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--sources", action="store_true")
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    tables = run(args.records, args.sources)
    if args.export:
        args.export.mkdir()
    for name, text in tables.items():
        path = (args.export or HERE) / name
        if args.export:
            path.write_bytes(text.encode())
        require(path.read_bytes() == text.encode(), f"changed {name}")
    print(tables["summary.tsv"], end="")


if __name__ == "__main__":
    main()
