"""Audit a balanced GPU panel and retain complete numerical failures for diagnosis."""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from statistics import median

LIVE = Path(__file__).resolve().parents[1] / "live"
sys.path[:0] = [str(LIVE / "layouts"), str(LIVE), str(LIVE.parent)]
from layouts.report import check_jax, quality
import live_jax as live
from live_jax import KEYS, digest, p95, require
from run import RUNNERS, orders, rust
from summary import check_peer, finite, ratios, rows, times, valid_block

from published.joint.stage import SOLO, SOURCES
from workspace.controls import SOURCE

JAX = {
    "jax4": SOURCE["control_jax.py"],
    "vjp": SOURCES["vjp"],
    "naive": SOURCES["naive"],
}
require(JAX["jax4"] == SOURCES["control"], "different joint control")


def read_peer(arm, data, log, design, reference, case):
    from pairs import SHARED

    peer = check_jax(
        data,
        design["anchor"],
        reference,
        case,
        design["inputs"],
        source=JAX[arm],
        require_close=False,
    )
    require(data["script_sha256"] == SOLO, "different JAX driver")
    require(data["other_xla_flags_sha256"] == digest(b""), "extra XLA flags")
    require(data["served"] is False, "different input source")
    settings = {k: peer.pop(k) for k in SHARED if k != "source_sha256"}
    require(design.setdefault("jax", settings) == settings, "different JAX runtime")
    (sample,) = data["trials"]
    block = sample["times_ns"]
    require(sample["changed"] == {}, "expected one JAX fit")
    mid, tail = median(block), p95(block)
    require((mid, tail) == (sample["median_ns"], sample["p95_ns"]), "wrong JAX time")
    task = case["task"]
    expected = [f"{task} median_ns {mid} p95_ns {tail}"]
    for name, result in data["checks"].items():
        fields = result["fields"]
        gaps = {k: v["max_abs"] for k, v in fields.items()}
        expected.append(
            f"{task} {name} close {result['close']} "
            f"first_loss {fields['losses']['first']} max_abs {gaps}"
        )
    lines = [
        line for line in log.read_text().splitlines()
        if line.partition(" ")[0] in live.CASES
    ]
    require(lines == expected, f"different JAX log in {log}")
    peer.update(
        checks=data["checks"],
        weights={k: data[k] for k in KEYS},
        allocator_peak_bytes=data.get("allocator", {}).get("peak_bytes_in_use"),
    )
    return sample, peer


def read(root, anchor, arms, count, program):
    os.environ["JAX_PLATFORMS"] = "cpu"
    raw = anchor.read_bytes()
    task = json.loads(raw)["task"]
    case = live.design(task)
    ref = live.read_values(anchor, case)
    require(
        ref["gamma"] == 0.95 and ref["learning_rate"] == live.DEFAULT_RATE, "prefix"
    )
    design = dict(
        task=task,
        repeats=count,
        arms=arms,
        anchor=digest(raw),
        inputs=live.canonical(live.values_record(ref, case)),
    )
    meta = iter(rows(root / "orders.jsonl"))
    trials, peers = [], []
    expected = {"orders.jsonl"}
    for index, order in enumerate(orders(arms, count, known=RUNNERS), 1):
        trial = {}
        for arm in order:
            key = f"{index:02}-{arm}"
            item = next(meta, None)
            require(
                item and item.pop("name") == key and item.pop("order") == list(order),
                f"wrong order at {key}",
            )
            log = root / (key + ".log")
            output = root / (key + ".json")
            expected.update((log.name, output.name))
            (data,) = rows(output)
            if arm in JAX:
                data, peer = read_peer(arm, data, log, design, ref, case)
                item.update(peer)
                peers.append(item)
            else:
                require(
                    data == rust(log) and data["verified"] is True, f"bad {key} log"
                )
                require({k: data[k] for k in case} == case, "different Rust case")
                if arm == "published":
                    require(data.get("arm") == arm, "wrong optimizer")
                    item["adopt_ns"] = data["adopt_ns"]
                else:
                    require(
                        "arm" not in data and "adopt_ns" not in data, "wrong Rust arm"
                    )
            item.update(timed=data["times_ns"], warmup=data["warmup_ns"])
            trial[arm] = item
        trials.append(trial)
    require(next(meta, None) is None, "extra process")
    require(expected == {p.name for p in root.iterdir()}, "extra panel files")
    # Each verified Rust fit matches the same anchor bitwise. For a Rust-only
    # panel project that anchor directly through the same CPU scoring path.
    if not peers:
        peers.append({"weights": {k: ref[k][1] for k in KEYS}})
    quality(program, case, ref, peers)
    design["rust_policy"] = {k: v["rust"] for k, v in peers[0]["policy"].items()}
    return {"design": design, "trials": trials}


def gate(row, arm, design, case):
    require(row["source_sha256"] == JAX[arm], "different JAX worker")
    check_peer(row, design["inputs"])
    for key, result in row["policy"].items():
        require(result["rust"] == design["rust_policy"][key], "different Rust score")
    peak = row["allocator_peak_bytes"]
    require(peak is None or (type(peak) is int and peak >= 0), "bad allocator peak")
    checks = row["checks"]
    require(set(checks) == {"gradient", "live"}, "missing numerical gate")
    for result in checks.values():
        fields = result["fields"]
        require(set(fields) == {"losses", *KEYS}, "missing numerical field")
        for key, field in fields.items():
            n, gap, first = field["different"], field["max_abs"], field["first"]
            require(type(n) is int and n >= 0 and finite(gap) and gap >= 0, "bad gap")
            require((n == 0) == (first is None), "bad numerical witness")
            if first is not None:
                index = first["index"]
                require(type(index) is int and index >= 0, "bad mismatch position")
                if key == "losses":
                    require(first["step"] == index + 1 <= case["next_step"], "bad step")
                x, y = first["actual"], first["reference"]
                require(finite(x) and finite(y), "invalid comparison")
                tolerance = live.ATOL + live.RTOL * abs(y)
                require(
                    first["tolerance"] == tolerance
                    and tolerance < abs(x - y) == first["abs_difference"] <= gap,
                    "bad mismatch",
                )
        passed = all(v["different"] == 0 for v in fields.values())
        require(result["close"] is passed, "wrong comparison status")
    fields = checks["live"]["fields"]
    require(
        row["peak_loss"] == fields["losses"]["max_abs"]
        and row["peak_weight"] == max(fields[k]["max_abs"] for k in KEYS),
        "wrong peak",
    )
    return all(c["close"] for c in checks.values())


def validate(design, trials):
    arms = design["arms"]
    case = live.design(design["task"])
    policy = design["rust_policy"]
    require(set(policy) == {"online", "target", "next_online"}, "bad Rust checkpoints")
    for score in policy.values():
        require(all(finite(score[k]) for k in ("start", "mean", "q_rmse")), "bad score")
    require(bool(set(arms) & JAX.keys()) == ("jax" in design), "wrong runtime")
    if "jax" in design:
        runtime = design["jax"]
        require(runtime["script_sha256"] == SOLO, "different JAX driver")
        require(
            re.fullmatch("[0-9a-f]{64}", runtime["controls_sha256"]), "bad schedule"
        )
        cpus = runtime["affinity"]
        require(
            cpus
            and cpus == sorted(set(cpus))
            and all(type(x) is int and x >= 0 for x in cpus),
            "invalid JAX CPU affinity",
        )
        for key in ("jax", "numpy", "gpu"):
            require(isinstance(runtime[key], str) and runtime[key], "missing runtime")
    for key in ("anchor", "inputs"):
        require(re.fullmatch("[0-9a-f]{64}", design[key]), f"bad {key}")
    expected = list(orders(arms, design["repeats"], known=RUNNERS))
    require(len(trials) == len(expected), "incomplete panel")
    for trial, order in zip(trials, expected, strict=True):
        require(list(trial) == list(order), "shuffled or missing process")
        for arm, row in trial.items():
            ok = gate(row, arm, design, case) if arm in JAX else True
            require(
                row["ok"] is ok
                and type(row["code"]) is int
                and row["code"] == int(not ok),
                "wrong process status",
            )
            for field in ("maxrss_kib", "elapsed_ns"):
                require(type(row[field]) is int and row[field] > 0, f"wrong {field}")
            for key in ("timed", "warmup"):
                require(valid_block(row[key], case[key + "_groups"]), "invalid timings")
            require(("adopt_ns" in row) == (arm == "published"), "missing handoff")
            adopt = row.get("adopt_ns", 0)
            require(type(adopt) is int and adopt >= 0, "bad handoff")
            require(
                sum(row["timed"] + row["warmup"]) + adopt <= row["elapsed_ns"],
                "bad wall time",
            )
    return case


def summarize(panel):
    design, trials = panel["design"], panel["trials"]
    case = validate(design, trials)
    results, blocks = {}, {}
    for arm in design["arms"]:
        group = [t[arm] for t in trials]
        failed = [i for i, r in enumerate(group, 1) if not r["ok"]]
        result = results[arm] = dict(passed=len(group) - len(failed), failed=failed)
        if arm in JAX:
            scores = [s for r in group for s in r["policy"].values()]
            result.update(
                trajectories=len({r["trajectory"] for r in group}),
                peak_loss=max(r["peak_loss"] for r in group),
                peak_weight=max(r["peak_weight"] for r in group),
                peak_q=max(s["max_abs_q"] for s in scores),
                changed_state_checks=sum(len(s["changed_states"]) for s in scores),
                policy={
                    k: {
                        m: median(r["policy"][k]["jax"][m] for r in group)
                        for m in ("start", "mean", "q_rmse")
                    }
                    for k in design["rust_policy"]
                },
            )
            if failed:
                result["mismatches"] = {
                    i: {
                        name: {
                            k: v["first"] for k, v in c["fields"].items()
                            if v["different"]
                        }
                        for name, c in group[i - 1]["checks"].items()
                        if not c["close"]
                    }
                    for i in failed
                }
                continue
        blocks[arm] = [r["timed"] for r in group]
        result.update(times(blocks[arm], case))
        rss = [r["maxrss_kib"] / 1024 for r in group]
        result["rss_mib"] = {"median": median(rss), "max": max(rss)}
        if arm == "published":
            adopt = [r["adopt_ns"] for r in group]
            result["adopt_ns"] = {"median": median(adopt), "max": max(adopt)}
    effects = {
        f"{x}/{y}": ratios(blocks[x], data)
        for i, (y, data) in enumerate(blocks.items())
        for x in list(blocks)[i + 1 :]
        if len(trials) >= 12
    }
    return dict(
        task=case["task"],
        pairs=len(trials),
        ok=len(blocks) == len(results),
        arms=results,
        ratios=effects,
        rust_policy=design["rust_policy"],
        device_peak_mib=None,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    parser = cli.add_subparsers(dest="cmd", required=True)
    save = parser.add_parser("save", help="verify raw logs and archive every process")
    save.add_argument("folder", type=Path)
    save.add_argument("anchor", type=Path)
    save.add_argument("archive", type=Path)
    save.add_argument("arms", nargs="+", choices=RUNNERS)
    save.add_argument("--program", required=True, type=Path, help="CPU q_control")
    save.add_argument("--repeats", type=int, default=2)
    parser.add_parser("summary").add_argument("archive", type=Path)
    args = cli.parse_args()
    if args.cmd == "save":
        panel = read(args.folder, args.anchor, args.arms, args.repeats, args.program)
    else:
        (panel,) = rows(args.archive)
    report = summarize(panel)
    if args.cmd == "save":
        encoded = json.dumps(panel, allow_nan=False, separators=(",", ":"))
        with args.archive.open("x") as output:
            print(encoded, file=output)
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(not report["ok"])


if __name__ == "__main__":
    sys.exit(main())
