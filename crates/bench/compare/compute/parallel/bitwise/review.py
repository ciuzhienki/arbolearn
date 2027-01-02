"""Rebuild every timing gate, prefix and work count from a complete bitwise collection."""

import argparse
import csv
import io
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean, median

import study
from solver import HERE, NAMES, H, source, verify

# isort: split
# Use the checked duration and digest readers loaded by study.
import cost
from ledger import Ledger, check_cpu, check_device, ledger, locked, signature, stamp
from plan import PAGES, hosts, require


def panel():
    key = bytes.fromhex((HERE / "reveal.txt").read_text().strip())
    expected = sha256(key).hexdigest()
    study.committed(expected)
    return study.requests(key), expected


def read(path):
    cases, commitment = panel()
    stream = ledger(path)
    groups = defaultdict(Ledger)
    telemetry = Ledger()
    checks = {}
    prefix = {}

    def take(kind, pt=None):
        r = next(stream, None)
        require(r is not None and r["kind"] == kind, "incomplete " + kind)
        if pt:
            require(
                (r["cohort"], r["page"], r["b"]) == pt and r["h"] == H, "request order"
            )
        return r

    start = take("start")
    require(
        start["lock"] == locked() and start["local"] == study.lock(), "input revision"
    )
    require(
        start["commitment"] == commitment and len(start["affinity"]) == 1, "execution"
    )
    ready = take("ready")
    require(ready["info"]["source"] == sha256(source()).hexdigest(), "kernel")
    require("--fmad=false" in ready["info"]["options"], "implicit contraction")
    last = start["start_ns"] + ready["wall_ns"]
    for pt in study.order():
        cohort, page, b = pt
        group = groups[cohort]
        m = take("model", pt)
        group.models[H, b, page] = m
        require(
            m["request"] == sha256(study.request(cases[pt])).hexdigest(), "requests"
        )
        (row,) = m["data"]
        require(
            (
                int(row["horizon"]),
                int(row["batch"]),
                int(row["pairs"]),
                int(row["bytes"]),
            )
            == (H, b, H * b, 8 * b * (10 * H + 4)),
            "input sizes",
        )
        require(
            m["wall_ns"]
            >= int(row["total_ns"])
            == sum(int(row[k + "_ns"]) for k in ("generate_pack", "validate", "write")),
            "generation",
        )
        digests = m["inputs"].copy()
        require(
            set(digests) == {"rows", "tail", "initial"}
            and all(map(signature, digests.values())),
            "hash",
        )
        for i, slot, spec in study.schedules():
            record = take("device", pt)
            code = check_device(record, H, b, page, i, slot, spec, last)
            last = record["end_ns"]
            require(digests.setdefault(spec.method, code) == code, "changed response")
            if spec.method in NAMES:
                require(code == digests["full"], "timed repair")
            group.device[H, b, page, i, spec.method] = record
            telemetry.device[pt, i, spec.method] = record
        report = take("checks", pt)
        require(
            stamp(report["wall_ns"]) and signature(report["answers"]["full"]["links"]),
            "diagnostic",
        )
        require(signature(report["answers"]["newton"]["links"]), "prediction")
        measurements = verify(report["answers"], b, digests["full"], digests["newton"])
        checks[pt] = (measurements, report["wall_ns"])
        for name, key in hosts(page, b):
            r = take("processor", pt)
            require(check_cpu(r, H, b, name, key) == digests["full"], "host control")
            digests[name] = r["digest"]
            group.host[H, b, page, name, key] = r
        end = take("done", pt)
        require(digests == end["digests"], "digest inventory")
        first = prefix.setdefault((cohort, page), {})
        for k, v in digests.items():
            word = end["prefixes"][k]
            require(
                signature(word) and first.setdefault(k, word) == word, "prefix change"
            )
            if b == 1:
                require(v == word, "single lane")
        require(first == end["prefixes"], "prefix list")

    for p in PAGES:
        one = checks["new", p, 1][0]
        large = checks["new", p, 32][0]
        require(all(one[n] == large[n][:1] for n in NAMES), "diagnostic prefix")
    last_record = take("end")
    require(
        last_record["end_ns"] >= last and next(stream, None) is None, "record count"
    )
    info = last_record["info"].copy()
    info["functions"] = {}
    require(info == ready["info"], "device changed")
    for group in groups.values():
        group.end = last_record
    return groups, checks, telemetry


def work(steps):
    result = {}
    for field in steps[0]:
        values = [s[field] for s in steps if s[field] >= 0]
        result[field + "_n"] = len(values)
        result[field + "_mean"] = fmean(values) if values else "-"
        result[field + "_max"] = max(values, default="-")
    result["clean"] = sum(x["first"] == 0 for x in steps)
    result["one_dirty"] = sum(x["first"] == 1 for x in steps)
    result["serial_free"] = sum(x["serial"] == 0 for x in steps)
    result["extra_pairs_mean"] = 8 * fmean(x["parallel"] + x["serial"] for x in steps)
    result["extra_pairs_max"] = 8 * max(x["parallel"] + x["serial"] for x in steps)
    return result


def tables(path):
    require(
        {f.name for f in path.iterdir()} == {"timing.jsonl", "telemetry.csv"},
        "collection",
    )
    groups, checks, clock = read(path / "timing.jsonl")
    out = defaultdict(list)
    for cohort, b in [("stress", 1), ("new", 1), ("new", 32)]:
        point = {"cohort": cohort, "b": b}
        group = groups[cohort]
        costs = [checks[cohort, p, b][1] for p in PAGES]
        out["setup"].append(
            {
                **point,
                "diagnostic_us": median(costs) / 1e3,
                "generate_us": median(group.models[H, b, p]["wall_ns"] for p in PAGES)
                / 1e3,
            }
        )
        for spec in study.SPECS:
            name = spec.method
            times, meta = cost.device(group, H, b, spec)
            if name in NAMES:
                steps = [step for p in PAGES for step in checks[cohort, p, b][0][name]]
                amounts = work(steps)
                out["work"].append({**point, "method": name, **amounts})
                meta["paired"] += b * amounts["extra_pairs_mean"]
                meta.update(affine_scans=5 * b, add_scans=0, slope_rows=8 * b * H)
            meta["ordered_adds"] = 0 if name == "newton" else 2 * b * H
            out["device"].append({**point, **meta})
            out["times"].extend({**point, **r} for r in times)
            if spec.stride:
                for route in cost.ROUTES:
                    ratio = cost.relative(group, H, b, name, route)
                    gate = "-"
                    if cohort == "new" and route == "chronological" and name in NAMES:
                        gate = int(
                            ratio["pages_at_target"] >= 5
                            and max(ratio["before"], ratio["after"]) <= 0.75
                        )
                    del ratio["primary_pass"]
                    out["ratios"].append({**point, **ratio, "eligible": gate})
        for name in ["serial"] if b == 1 else ["serial", "four"]:
            times, meta = cost.host(group, H, b, name)
            out["host"].append({**point, **meta})
            out["times"].extend({**point, **r} for r in times)
    out["telemetry"] = cost.telemetry(clock, path / "telemetry.csv")
    return out


def render(rows):
    f = io.StringIO()
    stream = csv.DictWriter(
        f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
    )
    stream.writeheader()
    for row in rows:
        stream.writerow(
            {
                k: format(v, ".10g") if isinstance(v, float) else v
                for k, v in row.items()
            }
        )
    return f.getvalue().encode()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    data = tables(args.records)
    folder = HERE / "tables"
    if args.output:
        args.output.mkdir()
    else:
        require({p.stem for p in folder.glob("*.tsv")} == set(data), "table set")
    for name, rows in data.items():
        file = name + ".tsv"
        expected = render(rows)
        if args.output:
            (args.output / file).write_bytes(expected)
        else:
            require((folder / file).read_bytes() == expected, file)
        print(file, len(rows), sha256(expected).hexdigest())


if __name__ == "__main__":
    main()
