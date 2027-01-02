# usage: python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]
"""Recreate the paired timing comparisons and require both CPU records."""

import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

import build
from model import (
    ARMS,
    CASES,
    CONTROLS,
    PARAMS,
    SIZES,
    SPANS,
    STEPS,
    dimensions,
    require,
)
from panel import ARCHES, PANELS, RESULTS, digest, names, read, scores, seeds

HERE = Path(__file__).resolve().parent
USAGE = "python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]"
N = 80
RANK = 25
FAMILY = 72
MARGIN = Fraction(21, 20)
HARM = Fraction(5, 4)
REFERENCES = tuple(a for a in ARMS if a not in ("repeat", "pair"))


def bound(rank):
    return Fraction(2 * FAMILY * sum(math.comb(N, j) for j in range(rank)), 2**N)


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


def estimate(rows, ref, arm):
    pairs = []
    for row in rows:
        ts = times(row)
        order = list(ts)
        pairs.append(
            (
                Fraction(ts[ref]["elapsed"], ts[arm]["elapsed"]),
                order.index(ref) < order.index(arm),
            )
        )
    ratios = [v for v, _ in pairs]
    ordered = sorted(ratios)
    require(
        len(ratios) == N
        and all(
            sum(flag for _, flag in pairs[i : i + N // 2]) == N // 4
            for i in (0, N // 2)
        ),
        "paired order",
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


def noise(rows, control, clock, host_ok):
    minimum = min(
        t["elapsed"] for r in rows for t in r["timings"] if t["arm"] != "resume"
    )
    tick = max(clock, max(r["process"]["median_tick_ns"] for r in rows))
    order = control["ref_first"] / control["ref_last"]
    qualified = (
        host_ok
        and minimum >= max(1_000_000, 10_000 * tick)
        and all(
            1 / MARGIN <= v <= MARGIN
            for v in (order, *(control[k] for k in ("low", "high", "a", "b")))
        )
    )
    return {
        "minimum_ns": minimum,
        "tick_ns": tick,
        "order_ratio": order,
        "max_spike": max(control["best"], 1 / control["worst"]),
        "spikes": control["severe"] + control["reverse"],
        "host_ok": int(host_ok),
        "quiet": int(qualified),
    }


def result(stats, quiet):
    if not quiet:
        return "descriptive"
    lower = min(stats[k] for k in ("low", "a", "b", "ref_first", "ref_last"))
    upper = max(stats[k] for k in ("high", "a", "b", "ref_first", "ref_last"))
    if lower > MARGIN:
        return "faster"
    if upper < 1 / MARGIN:
        return "slower"
    if lower >= 1 / MARGIN and upper <= MARGIN:
        return "inside"
    return "unresolved"


def primary(summary):
    criteria = [
        r["decision"]
        for r in summary
        if r["workload"] == "mix" and r["reference"] == "static"
    ]
    require(len(criteria) == 2, "missing primary results")
    if "descriptive" in criteria:
        return "unresolved"
    return "supported" if criteria == ["faster", "faster"] else "failed"


def worst(rows, ref):
    _, i, t = min(
        (Fraction(t[ref]["elapsed"], t["pair"]["elapsed"]), i, t)
        for i, t in enumerate(map(times, rows))
    )
    work = t["pair"]["work"]
    return {
        "panel": "a" if i < N // 2 else "b",
        "trial": i % (N // 2),
        "reference_ns": t[ref]["elapsed"],
        "pair_ns": t["pair"]["elapsed"],
        **{k: work[k] for k in ("checks", "lookups", "indexed", "refreshes")},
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
                "probe_ns": w["probe_ns"],
                "lookup_ns": w["lookup_ns"],
                "restore_ns": w["restore_ns"],
                "update_ns": t["trained"]
                - t["ready"]
                - w["probe_ns"]
                - w["lookup_ns"]
                - w["restore_ns"],
                "export_ns": t["exported"] - t["trained"],
                "drop_ns": t["elapsed"] - t["exported"],
                **{
                    k: w[k]
                    for k in (
                        "checks",
                        "lookups",
                        "tables",
                        "indexed",
                        "refreshes",
                        "hidden",
                        "heads",
                    )
                },
                "cursor": STEPS - w["indexed"],
                "multiplies": 127 * (13 * w["hidden"] + w["heads"]),
                "target_comparisons": w["indexed"] - w["tables"],
                "unchanged_words": (w["indexed"] - w["refreshes"]) * PARAMS,
                "copied_words": w["refreshes"] * PARAMS,
            }
        )
    return {
        **{k: median(e[k] for e in entries) for k in entries[0]},
        "peak_payload": max(times(r)[arm]["work"]["payload"] for r in rows),
        "total_fit_ns": sum(e["fit_ns"] for e in entries),
    }


def decisions(rows, arm):
    counts = Counter()
    for row in rows:
        sizes = dimensions(row["seed"], row["workload"])
        spans = times(row)[arm]["work"]["decisions"]
        counts.update(zip(sizes, spans, strict=True))
    for n in SIZES:
        choices = [counts[n, s] for s in SPANS]
        if sum(choices):
            yield {
                "batch": n,
                "blocks": sum(choices),
                **dict(zip(CONTROLS, choices, strict=True)),
            }


def totals(headers, panels):
    for key, h in headers.items():
        rows = panels[key]
        times_all = [t for r in rows for t in r["timings"]]
        observations = [
            d[side] for d in [h, *h["launches"]] for side in ("before", "after")
        ]
        pressures = [
            o["pressure_10s"] for o in observations if o["pressure_10s"] is not None
        ]
        governors = [g for x in h["launches"] for g in x["governors"]]
        yield {
            "panel": key,
            "processes": len(h["launches"]),
            "fits": len(times_all),
            "updates": len(times_all) * STEPS,
            "restores": sum(t["work"]["restored"] for t in times_all),
            "agreed_decisions": len(rows) * 26,
            "panel_ns": h["elapsed_ns"],
            "process_ns": sum(x["elapsed_ns"] for x in h["launches"]),
            "generation_ns": sum(
                r["process"]["generation"] for r in rows if r["workload"] == "mix"
            ),
            "shared_ns": sum(r["common"] for r in rows),
            "check_ns": sum(r["check"] for r in rows),
            "fit_ns": sum(t["elapsed"] for t in times_all),
            "resume_fit_ns": sum(
                t["elapsed"] for t in times_all if t["arm"] == "resume"
            ),
            "max_load": max(o["load"][0] for o in observations),
            "max_pressure": max(pressures, default="unknown"),
            "pressure_missing": len(observations) - len(pressures),
            "governor_changes": sum(g != h["host"]["governor"] for g in governors),
            "max_tick_ns": max(r["process"]["median_tick_ns"] for r in rows),
        }


def calibration(panels, spans):
    for n, span in zip(SIZES, spans, strict=True):
        prefix = {"batch": n, "selected": CONTROLS[SPANS.index(span)]}
        yield {
            **prefix,
            **{
                f"{phase}_{arm}_ns": value
                for phase in ("develop", "validation")
                for arm, value in scores(panels[phase], n).items()
            },
        }


def summaries(arch, records, out):
    headers, panels, _, _, spans, host_ok = records
    for table, rows in (
        ("selection", calibration(panels, spans)),
        ("checks", totals(headers, panels)),
    ):
        out[table].extend({"arch": arch, **r} for r in rows)
    for task in CASES:
        group = {"arch": arch, "workload": task}
        rows = [r for k in ("a", "b") for r in panels[k] if r["workload"] == task]
        control = estimate(rows, "cursor", "repeat")
        guard = noise(rows, control, headers["a"]["host"]["clock_ns"], host_ok)
        out["controls"].append({**group, **control, **guard})
        for ref in REFERENCES:
            comparison = {**group, "reference": ref}
            stats = estimate(rows, ref, "pair")
            decision = result(stats, guard["quiet"])
            allowed = (
                decision == "faster" and not stats["severe"] and not guard["spikes"]
            )
            out["summary"].append(
                {**comparison, **stats, "decision": decision, "clear": int(allowed)}
            )
            out["cases"].append({**comparison, **worst(rows, ref)})
        for arm in (*ARMS, "resume"):
            label = {**group, "arm": arm}
            out["costs"].append({**label, **cost(rows, arm)})
            if arm != "resume":
                out["choices"].extend({**label, **v} for v in decisions(rows, arm))


def compare(first, second):
    for phase in PANELS:
        for a, b in zip(first[phase], second[phase], strict=True):
            require(
                all(a[k] == b[k] for k in ("seed", "trial", "workload", *RESULTS)),
                "cross-CPU mismatch",
            )


def check_folder(folder):
    expected = {folder / name for a in ARCHES for name in names(a, PANELS)}
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and set(folder.iterdir()) == expected
        and all(p.is_file() and not p.is_symlink() for p in expected),
        "incomplete or extra records",
    )


def run(folder, sources=False):
    check_folder(folder)
    manifest = build.registered() if sources else build.inventory()
    require(manifest == (HERE / "source.sha256").read_bytes(), "study source identity")
    commitment = (HERE / "seeds.sha256").read_text().split()[0]
    values = seeds(HERE / "seeds.txt", commitment)
    expected = {
        "study": build.sha(manifest),
        "source": (HERE / "base.sha256").read_text().split()[0],
        "seeds": commitment,
        **{k: digest(p) for k, p in build.PROGRAMS.items()},
    }
    out = {
        k: []
        for k in (
            "summary",
            "controls",
            "cases",
            "costs",
            "choices",
            "checks",
            "selection",
        )
    }
    previous = None
    for arch in ARCHES:
        initial = json.loads((folder / f"{arch}-develop.attempt.json").read_bytes())
        host = initial["host"]
        cfg = initial["build"]
        require(
            host["arch"] == arch
            and all(cfg[k] == value for k, value in expected.items()),
            "build identity",
        )
        for k in ("rustc", "cargo", "cross", "zig"):
            expected[k] = cfg[k]
        records = read(folder, PANELS, host, cfg, values)
        if previous:
            compare(previous, records[1])
        previous = records[1]
        summaries(arch, records, out)
    require(len(out["summary"]) + len(out["controls"]) == FAMILY, "comparison count")
    for row in out["summary"]:
        row["primary"] = (
            primary(out["summary"])
            if row["workload"] == "mix" and row["reference"] == "static"
            else ""
        )
    return {
        "records.sha256": "".join(
            f"{digest(p)}  {p.name}\n" for p in sorted(folder.iterdir())
        ),
        **{f"{k}.tsv": render(rows) for k, rows in out.items()},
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
