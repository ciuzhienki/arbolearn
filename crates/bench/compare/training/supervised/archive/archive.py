"""Pack or verify one directory of supervised panel outputs. Standard library only."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from _audit import SIDES, derived, outside, require, validate

DYNAMIC = ("order", "rust_setup_ns", "first_call_ns", "sm_mhz", "times_ns", "memory")
LEGACY_FORMAT = "supervised-pairs-v1"
FORMAT = "supervised-pairs-v2"
EXIT_CHECKS = ("matched", "trajectory_match")


def line(data):
    return (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hashes(root):
    path = root / "hashes"
    out = {}
    if path.is_file():
        for row in path.read_text().splitlines():
            digest, filename = row.split(maxsplit=1)
            name = Path(filename).name
            require(
                name not in out and re.fullmatch("[0-9a-f]{64}", digest),
                "invalid source hashes",
            )
            out[name] = digest
    return out


def source(root, *, legacy_exit=False):
    names = sorted(f.stem for f in root.glob("*.json"))
    require(
        names and names == sorted(f.stem for f in root.glob("*.exit")),
        "unpaired JSON and exit files",
    )
    header = {"format": LEGACY_FORMAT if legacy_exit else FORMAT}
    if not legacy_exit:
        header["exit_checks"] = list(EXIT_CHECKS)
    yield {**header, "cases": names, "hashes": hashes(root)}
    for name in names:
        raw = (root / f"{name}.json").read_bytes()
        status = int((root / f"{name}.exit").read_bytes())
        require(status in (0, 1), f"{name} failed to complete")
        report = json.loads(raw)
        trials = report["trials"]
        # Keep insertion order so a replay must recover the exact original bytes.
        for key in ("trials", "summary", "paired", "memory"):
            if key in report:
                report[key] = None
        yield {"case": name, "exit": status, "sha256": sha(raw), "report": report}
        profiles = {}
        for t in trials:
            changing = {k: t[k] for k in DYNAMIC if k in t}
            for k in changing:
                t[k] = None
            changing["jax_setup_ns"] = t["jax"]["setup_ns"]
            t["jax"]["setup_ns"] = None
            key = line(t)
            if key not in profiles:
                profiles[key] = len(profiles)
                yield {"profile": t}
            yield {"use": profiles[key], **changing}


def restore(rows):
    meta = next(rows)
    require(
        meta.get("format") in (FORMAT, LEGACY_FORMAT) and meta.get("cases"),
        "empty or unknown archive",
    )
    strict = meta["format"] == FORMAT
    require(
        meta.get("exit_checks") == list(EXIT_CHECKS)
        if strict
        else "exit_checks" not in meta,
        "inconsistent exit checks for archive version",
    )
    reports = {}
    for name in meta["cases"]:
        require(re.fullmatch(r"[\w-]+", name) and name not in reports, "invalid case")
        record = next(rows)
        require(name == record["case"], "case order changed")
        report = record["report"]
        trials, profiles = [], []
        for _ in range(report["pairs"]):
            item = next(rows)
            if "profile" in item:
                profiles.append(item["profile"])
                item = next(rows)
            index = item.pop("use")
            require(
                type(index) is int and 0 <= index < len(profiles), "no matching profile"
            )
            t = profiles[index].copy()
            t["jax"] = t["jax"] | {"setup_ns": item.pop("jax_setup_ns")}
            require(set(item) == set(t).intersection(DYNAMIC), "wrong pair fields")
            t.update(item)
            trials.append(t)
        report["trials"] = trials
        try:
            validate(report, record["exit"], strict_exit=strict)
        except ValueError as error:
            raise ValueError(f"{name} ({meta['format']}) {error}") from error
        report.update(derived(report))
        require(
            sha(line(report)) == record["sha256"],
            f"{name} did not reproduce the raw report",
        )
        reports[name] = (report, record["exit"])
    require(next(rows, None) is None, "trailing archive entries")
    # A single archive has one build, one host configuration, and one device.
    first = next(iter(reports.values()))[0]
    execution = first["execution"]
    if meta["hashes"]:
        require(
            execution["program_sha256"] in meta["hashes"].values()
            and meta["hashes"]["jax_peer.py"] == execution["supervised_jax_sha256"],
            "different worker digest",
        )
    fixtures = {}
    for report, _ in reports.values():
        require(report["execution"] == execution, "execution configuration changed")
        spec = report["spec"]
        key = spec["objective"], tuple(spec["shape"]), spec["seed"]
        t = report["trials"][0]
        require(
            fixtures.setdefault(key, t["fixture"]) == t["fixture"],
            "different paired fixtures",
        )
        require(t["backend"] == first["trials"][0]["backend"], "mixed backend")
        require(
            t["jax"]["jax"] == first["trials"][0]["jax"]["jax"], "mixed JAX releases"
        )
    return reports


def failures(reports):
    """Count identical long-check outcomes. The long check has a single repeat."""
    for name, (report, _) in reports.items():
        counts = {}
        for trial in report["trials"]:
            if trial["trajectory_match"]:
                continue
            check = trial["checks"]["129"]
            pairs = list(zip(*(check[k]["losses"] for k in SIDES), strict=True))
            misses = [i for i, (x, y) in enumerate(pairs, 1) if outside(x, y)]
            differences = [abs(x - y) for x, y in pairs]
            peak = max(differences)
            gap = check["gap"]
            data = (
                len(misses),
                misses[0] if misses else "-",
                differences.index(peak) + 1 if peak else "-",
                peak,
                gap["params"]["max_abs"],
                gap["scores"]["max_abs"],
                check.get("disagreements", "-"),
            )
            counts[data] = counts.get(data, 0) + 1
        for (
            n,
            first,
            step,
            loss,
            params,
            scores,
            disagreements,
        ), count in counts.items():
            yield (
                f"| {name} | {count} | {n} | {first} | {step} | {loss:.6g} | "
                f"{params:.6g} | {scores:.6g} | {disagreements} |"
            )


def table(reports):
    yield "| Case | Median | P95 | Rows per Second | Paired Median | Paired P95 | Peak RSS |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for name, (report, _) in reports.items():
        cells = [name]
        if report["timing"] == "descriptive":
            for metric in ("median_us", "p95_us", "per_second"):
                values = [report["summary"][s][metric] for s in SIDES]
                cells.append(
                    " / ".join(
                        f"{x:,.0f}" if metric == "per_second" else f"{x / 1000:.3f}"
                        for x in values
                    )
                )
            cells.extend(
                f"{report['paired'][k]['median_ratio']:.3f}" for k in ("median", "p95")
            )
        else:
            cells.extend([report["timing"].replace("_", " "), "-", "-", "-", "-"])
        peak = next(x for x in report["memory"] if x["metric"] == "peak_mib")
        cells.append(
            " / ".join(
                "missing" if x is None else f"{x:.2f}"
                for x in (peak["rust_max_mib"], peak["peer_max_mib"])
            )
        )
        yield "| " + " | ".join(cells) + " |"
    if rows := list(failures(reports)):
        yield ""
        yield "### Failed Checks at 129 Updates"
        yield ""
        yield "| Case | Pairs | Misses | First Step | Peak Step | Loss Gap | Parameter Gap | Score Gap | Labels Changed |"
        yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        yield from rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, help="one JSONL archive per execution")
    cli.add_argument(
        "--pack", type=Path, help="create a new archive from this raw directory"
    )
    cli.add_argument(
        "--legacy-exit",
        action="store_true",
        help="pack v1 outputs from panel.py --legacy-exit (default v2 includes step 129)",
    )
    cli.add_argument(
        "--raw", type=Path, help="also verify against this original directory"
    )
    cli.add_argument(
        "--extract", type=Path, help="restore reports and exit codes in a new directory"
    )
    cli.add_argument("--readme", type=Path, help="verify the rendered results table")
    args = cli.parse_args()
    if args.legacy_exit and not args.pack:
        cli.error("--legacy-exit requires --pack")
    payload = (
        b"".join(map(line, source(args.pack, legacy_exit=args.legacy_exit)))
        if args.pack
        else args.archive.read_bytes()
    )
    rows = payload.splitlines()
    reports = restore(map(json.loads, rows))
    if root := args.raw or args.pack:
        legacy = json.loads(rows[0])["format"] == LEGACY_FORMAT
        require(
            payload == b"".join(map(line, source(root, legacy_exit=legacy))),
            "different source records",
        )
        for name, (report, status) in reports.items():
            require(
                (root / f"{name}.json").read_bytes() == line(report)
                and (root / f"{name}.exit").read_bytes() == f"{status}\n".encode(),
                "original bytes differ",
            )
    if args.pack:
        with args.archive.open("xb") as out:
            out.write(payload)
    if args.extract:
        args.extract.mkdir()
        for name, (report, status) in reports.items():
            (args.extract / f"{name}.json").write_bytes(line(report))
            (args.extract / f"{name}.exit").write_text(f"{status}\n")
    rendered = "\n".join(table(reports))
    if args.readme:
        require(rendered in args.readme.read_text(), "stale results table")
    print(rendered)


if __name__ == "__main__":
    main()
