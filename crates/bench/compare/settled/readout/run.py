"""Alternate two builds of the same Rust sources, differing only by collect.patch."""

import argparse
import csv
import hashlib
import os
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="current project root")
    parser.add_argument(
        "--applied", action="store_true", help="project already carries the patch"
    )
    parser.add_argument("work", type=Path, help="new output directory")
    parser.add_argument(
        "--source",
        choices=("current", "historical"),
        default="current",
        help="current includes the later retained patch; historical does not",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="check patch round trips without compiling",
    )
    parser.add_argument("--pairs", type=int, default=24, help="0 to validate only")
    parser.add_argument(
        "--cpu", type=int, help="optional Linux CPU for timed processes"
    )
    args = parser.parse_args()
    if args.source == "current" and not args.applied:
        parser.error("current sources require --applied")
    if args.prepare_only and not args.applied:
        parser.error("--prepare-only requires --applied to verify the round trip")
    if args.pairs < 0 or args.pairs % 24 != 0:
        parser.error("expected a nonnegative multiple of 24")
    if args.cpu is not None and args.cpu not in os.sched_getaffinity(0):
        parser.error("CPU not in allowed mask")

    patch = Path(__file__).resolve().with_name("collect.patch")
    retained = patch.parent.parent / "retained" / "retained.patch"
    print("patch", digest(patch), "source", args.source, flush=True)
    work = args.work.resolve()
    if work.is_relative_to((args.project / "src").resolve()):
        parser.error("work must be outside src")
    work.mkdir(parents=True, exist_ok=False)
    for path in sorted((args.project / "src").rglob("*.rs")):
        if path.is_symlink():
            raise ValueError(f"source symlink: {path}")
        dest = work / path.relative_to(args.project)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    (work / "probe.rs").write_bytes(Path(__file__).with_name("probe.rs").read_bytes())

    def run(cmd, **kw):
        return subprocess.run(cmd, cwd=work, check=True, timeout=240, **kw)

    # The archived patch predates the _scores module move. Adapt only its
    # context in the copied workspace; keep the locked original unchanged.
    if args.source == "current":
        original = patch.read_bytes()
        old = b"root::with_policy_in(n, scratch"
        if original.count(old) != 1:
            raise ValueError("unexpected collect patch context")
        patch = work / "collect-current.patch"
        patch.write_bytes(
            original.replace(old, b"root::_scores::with_policy_in(n, scratch")
        )

    def apply(patch_file, reverse=False):
        run(
            [
                "patch",
                "--batch",
                "--forward",
                "--fuzz=0",
                "-p1",
                *(["-R"] if reverse else []),
                "-i",
                str(patch_file),
            ]
        )

    if args.source == "current":
        apply(retained, reverse=True)
    if args.applied:
        apply(patch, reverse=True)

    rust = ["rustc", "--edition", "2024", "-C", "opt-level=3", "-C", "codegen-units=1"]
    variants = ("before", "after")
    if not args.prepare_only:
        run(["rustc", "-vV"])
        print("rustc flags", *rust[1:], flush=True)
    for variant in variants:
        root = work / variant
        root.mkdir()
        if variant == "after":
            apply(patch)
        if args.prepare_only:
            continue
        lib = f"{variant}/libarbolearn.rlib"
        run(
            [
                *rust,
                "--crate-name",
                "arbolearn",
                "--crate-type=rlib",
                "--cfg",
                'feature="search"',
                "src/lib.rs",
                "-o",
                lib,
            ]
        )
        run(
            [
                *rust,
                "probe.rs",
                "--extern",
                f"arbolearn={lib}",
                "-o",
                f"{variant}/probe",
            ]
        )
        with (root / "labels.txt").open("wb") as stream:
            run([f"./{variant}/probe", "check"], stdout=stream)

    if args.source == "current":
        apply(retained)
    if args.applied:
        original_paths = {
            p.relative_to(args.project) for p in (args.project / "src").rglob("*.rs")
        }
        staged_paths = {p.relative_to(work) for p in (work / "src").rglob("*.rs")}
        if original_paths != staged_paths:
            raise ValueError("patch changed the set of Rust source files")
        for path in original_paths:
            if (work / path).read_bytes() != (args.project / path).read_bytes():
                raise ValueError(f"patch failed to round trip: {path}")
    if args.prepare_only:
        print("patch round trip verified", flush=True)
        return
    before, after = ((work / v / "labels.txt").read_bytes() for v in variants)
    if before != after:
        raise ValueError(
            f"outputs differ, compare {{before,after}}/labels.txt under {work}"
        )
    print(
        "bitwise equal rows",
        len(before.splitlines()),
        hashlib.sha256(before).hexdigest(),
        flush=True,
    )
    if args.pairs == 0:
        return
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    positions = defaultdict(set)
    with (work / "pairs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "pair",
                "first",
                "case",
                "width",
                "touched",
                "visited",
                "operation",
                "reps",
                "blocks",
                "old_med_ns",
                "new_med_ns",
                "old_p95_ns",
                "new_p95_ns",
            ]
        )
        for pair in range(args.pairs):
            order = variants[::-1] if pair % 2 else variants
            rows = {}
            for name in order:
                text = run(
                    [f"./{name}/probe", "bench", str(pair)],
                    text=True,
                    stdout=subprocess.PIPE,
                ).stdout
                rows[name] = {
                    tuple(row[:-2]): tuple(map(float, row[-2:]))
                    for row in csv.reader(text.splitlines())
                }
            if len(rows["before"]) != 11 * 3 or list(rows["before"]) != list(
                rows["after"]
            ):
                raise ValueError("inconsistent workload")
            if pair % 24 == 0:
                positions.clear()
            for pos, key in enumerate(rows["before"]):
                if key[0] == "sampled":
                    positions[key].add(pos)
            if pair % 24 == 23 and (
                len(positions) != 24 or any(len(v) != 24 for v in positions.values())
            ):
                raise ValueError("incomplete workload rotation")
            for key, (m0, p0) in rows["before"].items():
                m1, p1 = rows["after"][key]
                writer.writerow([pair, order[0], *key, m0, m1, p0, p1])
            stream.flush()
            print("finished pair", pair + 1, order, flush=True)
    summarize(work / "pairs.csv", work / "summary.csv")


def summarize(pairs, target):
    """Reduce within each independent process pair before comparing the two builds."""
    groups = defaultdict(dict)
    with pairs.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(
                row[field]
                for field in (
                    "case",
                    "width",
                    "touched",
                    "visited",
                    "operation",
                    "reps",
                    "blocks",
                )
            )
            pair = int(row["pair"])
            times = tuple(
                float(row[f"{side}_{stat}_ns"])
                for stat in ("med", "p95")
                for side in ("old", "new")
            )
            if pair in groups[key] or not all(0 < t < float("inf") for t in times):
                raise ValueError(f"duplicate or invalid timing for {key}, pair {pair}")
            groups[key][pair] = times
    count = len(next(iter(groups.values())))
    if (
        len(groups) != 33
        or count % 24
        or any(set(rows) != set(range(count)) for rows in groups.values())
    ):
        raise ValueError("expected a complete rotation of pairs")
    with target.open("x", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(
            [
                "case",
                "width",
                "touched",
                "visited",
                "operation",
                "reps",
                "blocks",
                "pairs",
                "old_med_ns",
                "new_med_ns",
                "old_p95_ns",
                "new_p95_ns",
                "paired_med_speedup",
                "paired_p95_speedup",
                "faster_med",
                "faster_p95",
            ]
        )
        for key, samples in groups.items():
            m0, m1, p0, p1 = zip(*samples.values(), strict=True)
            row = [
                *key,
                count,
                *(round(statistics.median(ts), 4) for ts in (m0, m1, p0, p1)),
            ]
            for old, new in ((m0, m1), (p0, p1)):
                row.append(
                    round(
                        statistics.median(a / b for a, b in zip(old, new, strict=True)),
                        4,
                    )
                )
            for old, new in ((m0, m1), (p0, p1)):
                row.append(sum(a > b for a, b in zip(old, new, strict=True)))
            out.writerow(row)
    print("timings", pairs, "summary", target, flush=True)


if __name__ == "__main__":
    main()
