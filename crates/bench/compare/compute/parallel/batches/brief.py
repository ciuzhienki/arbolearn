"""Extract compact summaries and check the three thresholds against raw calls."""

import argparse
import json
import math
from pathlib import Path

import panels as p
import results
import review
from panels import require


def recompute(records):
    # Read the calls directly, independently of the parser for the main tables.
    medians = {}
    with (records / "jobs.jsonl").open() as f:
        for line in f:
            entry = json.loads(line)
            if "raw" not in entry:
                continue
            job = p.Job(*entry["job"])
            calls = [
                s.split("\t")
                for s in entry["raw"].splitlines()
                if s.startswith("call\t")
            ][3:]
            medians[job] = tuple(
                sorted(int(row[i]) for row in calls)[3] for i in (2, 3)
            )

    def time(job, variant="base"):
        return medians[job._replace(variant=variant)]

    passed = []
    for n, w, h in p.PRIMARY:
        for key in p.KEYS:
            s = p.Job(key, n, w, h, "base", "sep64")
            j = s._replace(method="joint64")
            a, b = time(s)
            c, d = time(j)
            split = 20 * time(s, "split")[1] * d >= 21 * time(j, "split")[1] * b
            passed.append(10 * c <= 9 * a and 20 * d <= 19 * b and split)
    return passed


def base(rows):
    for n, w, h, variant in p.cases():
        if variant != "base":
            continue
        for key in p.KEYS:
            data = {m: rows[p.Job(key, n, w, h, variant, m)] for m in p.METHODS}
            device = data["joint64"]
            setup = device["setup"]
            yield {
                "key": key,
                "roots": n,
                "width": w,
                "days": h,
                "slots": device["work"]["slots"],
                "points_actions": data["points"]["work"]["actions"],
                **{f"{m}_ns": d["timing"]["service_ns"] for m, d in data.items()},
                **{
                    f"{m}_first_ns": d["timing"]["setup_ns"] + d["timing"]["cold_ns"]
                    for m, d in data.items()
                },
                "joint64_upload_bytes": setup["input"]
                + setup["output"]
                + setup["roots"],
                "joint64_root_bytes": setup["roots"],
                "joint64_vs_pack3": results.catches_up(device, data["pack3"]),
                "max64_vs_points": results.catches_up(data["max64"], data["points"]),
            }


def errors(rows):
    for v in ("base", "shift", "mirror", "split"):
        for m in ("joint64", "joint32"):
            jobs = [
                j for j in rows if j.variant == v and j.method == m and j.key != p.DEV
            ]
            for role in jobs[0].roles:
                all_values = [rows[j]["stats"][role] for j in jobs]
                payload = {}
                for name in all_values[0]:
                    values = [entry[name] for entry in all_values]
                    if name.endswith(("worst", "error")):
                        payload[name] = max(values)
                    elif name.endswith("_sum"):
                        # Keep the published binary64 totals across Python versions.
                        payload[name] = math.fsum(values)
                    elif not name.endswith("mean"):
                        payload[name] = sum(values)
                yield {
                    "variant": v,
                    "method": m,
                    "rule": role,
                    "cases": len(jobs),
                    "roots": sum(j.n for j in jobs),
                    "decision_states": sum(rows[j]["work"]["states"] - 1 for j in jobs),
                    **payload,
                }


def summarize(records, lock):
    rows = review.inspect(records, lock)
    primary, gates = results.gates(rows)
    require(
        recompute(records) == [r["qualifies"] for r in primary],
        "threshold disagreement",
    )
    return {
        "primary.tsv": results.table(primary),
        "gates.tsv": results.table(gates),
        "services.tsv": results.table(list(base(rows))),
        "errors.tsv": results.table(list(errors(rows))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=p.LOCK)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tables = summarize(args.records, p.load(args.lock))
    if args.out:
        args.out.mkdir(exist_ok=False)
    for name, data in tables.items():
        if args.out:
            (args.out / name).write_bytes(data)
        else:
            require((p.HERE / name).read_bytes() == data, f"summary drift in {name}")
    print(tables["gates.tsv"].decode(), end="")


if __name__ == "__main__":
    main()
