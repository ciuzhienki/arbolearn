"""Rebuild transport comparisons from raw records on a CPU without retraining."""

import argparse
import json
from pathlib import Path

import attempt
import boards
import cost
import experiment as exp
import qualification
import routes
from routes import HERE, base, check, require, s


def session(folder, fresh, pending=None):
    meta = s.read(folder / "session.json")
    keys = meta.pop("keys")
    spec = exp.locked(keys)
    close = s.read(folder / "closed.json")
    a, b, c = meta["cpu"]
    exp.placement.physical(meta["topology"])
    require(
        len({a, b, c}) == 3
        and all(map(check.natural, (a, b, c)))
        and close["probe"] == c
        and len(meta["siblings"]) == len(set(meta["siblings"])) == 3
        and close["masks"]
        == [[a], *(routes.placement(name, [a, b]) for name in routes.JOBS)],
        "worker placement",
    )
    require(
        meta["source"] == s.sha(HERE / "source.sha256")
        and meta["build"]["source"] == spec["build"]["source"]
        and meta["build"]["library"] == s.library()
        and meta["build"]["parent"] == s.build_sources()
        and len(meta["transcript"]) == 64
        and bytes.fromhex(meta["transcript"]).hex() == meta["transcript"]
        and "multi_threading" in meta["cfg"]
        and "std" in meta["features"]
        and meta["purpose"] == ("repeat" if fresh else "registered"),
        "source or build mismatch",
    )
    require(
        {p.name for p in folder.iterdir()}
        == {"input", "session.json", "closed.json", "exact", *routes.JOBS}
        | ({"previous"} if "recovery" in meta else set()),
        "unexpected record",
    )
    records = s.inventory(folder)
    if not fresh:
        require(
            meta == attempt.registration(folder, meta, keys)
            and keys
            == (pending if pending is not None else s.read(HERE / "reveals.json"))
            and all(meta[k] == spec[k] for k in ("cpu", "build", "board")),
            "wrong claim",
        )
        if pending is None:
            s.workload.checked(HERE / "records.sha256", records)
    positions = boards.positions(keys[0])
    inputs = folder / "input"
    require(
        {p.name for p in inputs.iterdir()} == {s.MODEL, s.BOARDS}
        and s.sha(inputs / s.MODEL) == spec["model"]
        and (inputs / s.BOARDS).read_bytes() == boards.encode(positions),
        "wrong worker inputs",
    )
    return meta, keys, close, positions


def solve(folder, meta, close, positions):
    runtime = json.loads(
        (folder / "exact/runtime.json").read_bytes(), object_pairs_hook=check.unique
    )
    jobs = runtime["jobs"]
    labels, rows = exp.score(folder, positions)
    require(
        runtime["binary"] == meta["build"]["exact"]
        and meta["start"] <= close["exact_start"]
        and close["exact_start"] + jobs[-1]["end"]
        <= close["exact_end"]
        <= close["verified"]
        <= close["end"],
        "exact service bounds",
    )
    lines = (folder / "exact/p5.txt").read_text().splitlines()
    cost = [
        {
            "processes": len(jobs),
            "process_ns": sum(j["end"] - j["start"] for j in jobs),
            "cpu_ns": sum(j["cpu_ns"] for j in jobs),
            "label_ns": int(lines[41].split()[1]),
            "acquisition_ns": close["exact_end"] - close["exact_start"],
            "verification_ns": close["verified"] - close["exact_end"],
        }
    ]
    return labels, rows, cost


def extras(tables):
    exact = {
        (row["n"], row["empty"]): row
        for row in tables["exact"]
        if row["phase"] == "warm"
    }
    scores = {
        (r["n"], r["budget"], r["mode"], r["empty"]): r for r in tables["quality"]
    }
    for row in tables["timing"]:
        n, b, m, h = (row[k] for k in ("n", "budget", "mode", "empty"))
        stats = scores[n, b, m, h]
        ref = exact[n, h]
        require(
            row["requests"] == ref["requests"] and stats["roots"] == ref["unique"],
            "different exposure",
        )
        elapsed = row["total_ns"] / row["processes"] * 1e-9
        row.update(
            {
                "decisions_s": stats["roots"] / elapsed,
                "logical_expansions_s": stats["expansions"] / elapsed,
                "physical_rows_s": stats["physical"] / elapsed,
                "median_vs_exact": row["median_ns"] / ref["median_ns"]
                if row["cores"] == 1
                else None,
            }
        )


def tables(folder, fresh=False, *, pending=None):
    meta, keys, close, positions = session(folder, fresh, pending)
    labels, exact, overhead = solve(folder, meta, close, positions)
    end = close["verified"]
    expected, groups, runs = {}, [], []
    plans = {}
    collection = {}
    for i, name in enumerate(routes.JOBS):
        reqs = routes.requests(name, keys[1])
        usage, setup, records, clock = routes.read(
            folder / name, reqs, positions, labels, expected
        )
        require(end <= clock["started"], "overlapping workers")
        end = clock["started"] + clock["elapsed_ns"]
        require(end <= close["end"], "job outside session")
        mask = close["masks"][i + 1]
        cores = len(mask)
        cpu = usage["cpu_s"] * 1e9 / clock["elapsed_ns"]
        require(cpu <= cores + 0.01, "worker exceeded CPU allowance")
        warm = [r for r in records if r["phase"] == "warm"]
        timed = [r for r in records if r["phase"] == "time"]
        run = {
            **usage,
            "warm_ns": sum(r["ns"] for r in warm),
            "time_ns": sum(r["ns"] for r in timed),
        }
        for plan in setup["plans"]:
            prev = plans.setdefault(
                plan["n"], {k: plan[k] for k in ("eager_bytes", "inference_bytes")}
            )
            require(all(plan[k] == v for k, v in prev.items()), "plan storage changed")
        if not i:
            collection = exp.audit(expected, labels)
            runs.append(
                {
                    "kind": "audit",
                    "cores": cores,
                    "jobs": 1,
                    **{k: v for k, v in run.items() if k != "process"},
                }
            )
        else:
            pair, slot = divmod(i - 1, 2)
            groups.append(
                {
                    "pair": pair,
                    "slot": slot,
                    "cores": cores,
                    "records": records,
                    "usage": run,
                }
            )
    require(collection, "missing audit")
    for c in (1, 2):
        parts = [g["usage"] for g in groups if g["cores"] == c]
        samples = sum(p["samples"] for p in parts)
        row = {"kind": "service", "cores": c, "jobs": len(parts)}
        for key in runs[0]:
            if key in row:
                continue
            v = [p[key] for p in parts]
            if key in ("gpu_max", "peak_mib", "peak_kib", "before_mib"):
                row[key] = max(v)
            elif key in ("gpu_mean", "mean_w", "mean_mhz"):
                row[key] = sum(p[key] * p["samples"] for p in parts) / samples
            else:
                row[key] = sum(v)
        runs.append(row)
    for row in runs:
        row["busy_pct"] = 100 * row["cpu_s"] * 1e9 / (row["elapsed_ns"] * row["cores"])
    tables = {
        **collection,
        **cost.tables(groups),
        "exact": exact,
        "overhead": overhead,
        "resources": runs,
        "storage": [{"n": n, **v} for n, v in sorted(plans.items())],
    }
    require(
        (runs[0]["calls"], runs[0]["physical"]) == (69984, 311040)
        and all(
            (r["usage"]["calls"], r["usage"]["physical"]) == (38880, 219672)
            for r in groups
        ),
        "wrong inference budget",
    )
    extras(tables)
    qualification.join(tables)
    return {k + ".tsv": base.tsv(rows) for k, rows in tables.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    if args.fresh and (not args.out or args.out.resolve() == HERE):
        cli.error("a fresh run needs a separate output directory")
    output = tables(args.records, args.fresh)
    if args.out:
        args.out.mkdir()
    for name, data in output.items():
        if args.out:
            s.write(args.out / name, data)
        else:
            s.workload.checked(HERE / name, data)
    print(
        f"Verified {len(output)} transport tables, two exact solvers and six process pairs."
    )
