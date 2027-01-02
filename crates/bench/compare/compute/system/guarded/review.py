# usage: python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]
"""Verify both new registrations and reconstruct the cost of bypassing one-row tables."""

import argparse
import json
import sys
from pathlib import Path

import build
from model import CASES, require

sys.path.insert(1, str(build.prior.HERE))
from panel import ARCHES, PANELS, digest, encoded, names, read, seeds
from window import review as report

HERE = Path(__file__).resolve().parent
USAGE = "python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]"


def fallback(arch, panels):
    for group, task, rows in [
        ("calibration", "mix", panels["develop"] + panels["validation"]),
        *(
            (
                "blind",
                case,
                [r for p in ("a", "b") for r in panels[p] if r["workload"] == case],
            )
            for case in CASES
        ),
    ]:
        for arm in dict.fromkeys(t["arm"] for t in rows[0]["timings"]):
            works = [report.times(r)[arm]["work"] for r in rows]
            yield {
                "arch": arch,
                "subset": group,
                "workload": task,
                "arm": arm,
                "fits": len(works),
                "affected_fits": sum(w["discarded_tables"] > 0 for w in works),
                "built_tables": sum(w["tables"] + w["discarded_tables"] for w in works),
                "peak_discarded_bytes": max(w["discarded_bytes"] for w in works),
                "discarded_tables": sum(w["discarded_tables"] for w in works),
                "fallback_updates": sum(w["fallback_updates"] for w in works),
                "indexed_updates": sum(w["indexed"] for w in works),
                "lookup_rows": sum(w["lookups"] for w in works),
            }


def inputs():
    commitment = (HERE / "seeds.sha256").read_text().split()[0]
    values = seeds(HERE / "seeds.txt", commitment)
    old = build.prior.HERE
    previous = seeds(old / "seeds.txt", (old / "seeds.sha256").read_text().split()[0])
    require(set(previous).isdisjoint(values), "reused trial seeds")
    return commitment, values


def run(folder, sources=False):
    expected = {
        folder / n for a in ARCHES for n in (*names(a, PANELS), f"{a}-checked.json")
    }
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and set(folder.iterdir()) == expected
        and all(p.is_file() and not p.is_symlink() for p in expected),
        "incomplete or extra records",
    )
    manifest = build.registered() if sources else build.inventory()
    require(manifest == (HERE / "source.sha256").read_bytes(), "study source identity")
    commitment, values = inputs()
    expected = {
        "study": build.prior.sha(manifest),
        "source": (build.prior.HERE / "base.sha256").read_text().split()[0],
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
            "fallback",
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
        require(
            (folder / f"{arch}-checked.json").read_bytes()
            == encoded(
                {
                    "host": host,
                    "study": cfg["study"],
                    "binary": cfg["binary"],
                    "passed": 6,
                    "failed": 0,
                    "ignored": 1,
                }
            ),
            "offline checks",
        )
        records = read(folder, PANELS, host, cfg, values)
        if previous:
            report.compare(previous, records[1])
        previous = records[1]
        report.summaries(arch, records, out)
        out["fallback"].extend(fallback(arch, records[1]))
    require(
        len(out["summary"]) + len(out["controls"]) == report.FAMILY, "comparison count"
    )
    for row in out["summary"]:
        row["primary"] = (
            report.primary(out["summary"])
            if row["workload"] == "mix" and row["reference"] == "static"
            else ""
        )
    return {
        "records.sha256": "".join(
            f"{digest(p)}  {p.name}\n" for p in sorted(folder.iterdir())
        ),
        **{f"{k}.tsv": report.render(rows) for k, rows in out.items()},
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
