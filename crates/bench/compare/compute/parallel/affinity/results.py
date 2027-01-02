"""Verify the exact outputs and account for the mixed CPU and GPU work."""

import math
from fractions import Fraction
from itertools import product

import placement as p
from placement import HERE, check, order, original, require
from placement import shared as s


def audit(expected, labels):
    check.storage(expected)
    seen = {}
    summaries = []
    for n, budget in product(order.SHAPES, order.BUDGETS):
        starts = p.SINGLES if n == 1 else p.BATCHES
        losses = []
        gaps = {name: 0.0 for name in check.REALS}
        changed = 0
        for start in starts:
            ref = expected["capture", budget, start, n]
            host = expected["host", budget, start, n]
            for mode in order.MODES:
                row = expected[mode, budget, start, n]
                for key in ("action", "visits", *check.LOG):
                    require(
                        s.compact(row[key]) == s.compact(ref[key]),
                        "decision or work changed",
                    )
                if mode != "host":
                    for key in check.REALS:
                        require(
                            s.compact(row[key]) == s.compact(ref[key]),
                            "device output changed",
                        )
            for i in range(n):
                pos = start + i
                root = check.columns(ref, i)
                move = root["action"][0]
                chosen = labels[pos][move]
                losses.append(max(labels[pos].values()) - chosen)
                events = [wave[i] for wave in ref["trace"] if wave[i] is not None]
                discrete = (move, root["visits"], events)
                require(
                    seen.setdefault((budget, pos), discrete) == discrete,
                    "different trajectory for a batched root",
                )
                other = check.columns(host, i)
                changed += s.compact(root) != s.compact(other)
                for key in check.REALS:
                    diff = max(
                        abs(a - b) for a, b in zip(root[key], other[key], strict=True)
                    )
                    require(math.isfinite(diff), "non-finite difference")
                    gaps[key] = max(gaps[key], diff)
        summaries.append(
            {
                "n": n,
                "budget": budget,
                "roots": len(losses),
                "optimal": losses.count(0),
                "severe": losses.count(2),
                "regret": Fraction(sum(losses), len(losses)),
                "host_real_roots": changed,
                **{f"{k}_max": v for k, v in gaps.items()},
            }
        )
    return summaries


def session(folder, fresh):
    meta = s.read(folder / "session.json")
    keys = meta.pop("keys")
    p.verify(keys)
    close = s.read(folder / "closed.json")
    cpus = meta["cpus"]
    p.physical(meta["topology"])
    require(
        len(cpus) == 2
        and len({*cpus, meta["sampler"]}) == 3
        and len(meta["siblings"]) == len(set(meta["siblings"])) == 3
        and all(check.natural(i) for i in [*cpus, meta["sampler"]])
        and close["masks"] == [p.mask(name, cpus) for name in p.JOBS],
        "wrong CPU allocation",
    )
    require(
        meta["source"] == s.sha(HERE / "source.sha256")
        and meta["library"] == s.library()
        and meta["sources"] == s.build_sources()
        and len(meta["transcript"]) == 64
        and bytes.fromhex(meta["transcript"]).hex() == meta["transcript"]
        and "multi_threading" in meta["cfg"]
        and "std" in meta["features"]
        and meta["purpose"] == ("repeat" if fresh else "registered"),
        "changed collector or worker",
    )
    if not fresh:
        old = s.read(p.BASE / "timing.json")
        require(
            meta == s.read(HERE / "claim.json")
            and keys == s.read(HERE / "reveals.json")
            and all(old[k] == meta[k] for k in ("board", "rustc", "worker")),
            "wrong registration",
        )
        s.workload.checked(HERE / "records.sha256", s.inventory(folder))
    return meta, keys, close


def tables(folder, fresh=False):
    from contrasts import tables as paired

    header, keys, close = session(folder, fresh)
    boards, labels = s.inputs(folder / "input")
    timing, runs, first, expected = [], [], [], {}
    end = header["start"]
    for k, name in enumerate(p.JOBS):
        job = folder / name
        setup, rows, meta = check.read(
            job, p.requests(name, keys), boards, labels, expected
        )
        require(meta["started"] >= end, "overlapping collection")
        end = meta["started"] + meta["elapsed_ns"]
        require(end <= close["end"], "timing outside session")
        usage = original.resources(job, meta, setup, rows, name)
        masks = close["masks"][k]
        cores = len(masks)
        used = usage["cpu_s"] * 1e9 / meta["elapsed_ns"]
        require(used <= cores + 0.01, "CPU usage exceeds allowance")
        runs.append(
            {
                **usage,
                "cpus": ",".join(map(str, masks)),
                "cpu_per_wall": used,
                "busy_pct": 100 * used / cores,
            }
        )
        if name == "audit":
            summary = audit(expected, labels)
            continue
        pair, slot = divmod(k - 1, 2)
        first.extend(
            {
                "process": name,
                "mode": r["mode"],
                "n": r["n"],
                "budget": r["budget"],
                "ns": r["ns"],
            }
            for r in rows
            if r["phase"] == "warm"
        )
        timing.append({"pair": pair, "slot": slot, "cores": cores, "records": rows})
    all_tables = {**paired(timing), "runs": runs, "first": first, "agreement": summary}
    return {f"{key}.tsv": original.tsv(rows) for key, rows in all_tables.items()}
