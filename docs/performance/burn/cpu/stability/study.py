"""Reproduce the paired seed experiment with the temporary q_control test patch."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "bench/compare/training"))

import control_config as cfg
from control_drift import verify_prefix
from stability import blocks, columns, design


def observe(worker, problem, op):
    reply = cfg.call(worker, {op: 1})
    scores = reply["values"]
    losses = reply["losses"]
    n = problem["spec"]["steps"] if op == "train" else 0
    if len(losses) != n or not all(math.isfinite(x) and x >= 0 for x in losses):
        raise ValueError("invalid loss trace")
    decisions = {}
    for s, row in zip(problem["live"], scores, strict=True):
        legal = problem["legal"][s]
        if len(legal) != len(row) or not all(map(math.isfinite, row)):
            raise ValueError("invalid legal Q row")
        decisions[s] = legal[row.index(max(row))]
    outcome = cfg.call(worker, {"score": scores})
    if set(outcome) != {"start", "mean", "q_rmse"} or not all(
        map(math.isfinite, outcome.values())
    ):
        raise ValueError("invalid policy evaluation")
    outcome["policy"] = "a" + "".join(str(a) for a in decisions.values())
    return outcome, scores, decisions, losses


def check_change(worker, before, after):
    first, x, old, _ = before
    last, y, new, _ = after
    delta = last["mean"] - first["mean"]
    difference = cfg.call(worker, {"compare": [x, y]})
    effects = difference["states"]
    observed = {v["state"]: (v["old"], v["new"]) for v in effects}
    expected = {s: (a, new[s]) for s, a in old.items() if a != new[s]}
    if observed != expected or len(effects) != len(expected):
        raise ValueError("greedy actions differ from the evaluated policy")
    accounted = math.fsum(v["contribution"] for v in effects) + difference["residual"]
    for value in (difference["mean_delta"], accounted):
        if not math.isclose(value, delta, abs_tol=1e-9):
            raise ValueError("inconsistent occupancy decomposition")


def run_block(program, plan, block):
    base = {
        k: plan[k]
        for k in ("method", "engine", "batch", "hidden", "sync", "gamma", "rate")
    }
    replays = {}
    weights = {}
    for label, idx, task, d, w in block:
        record = {
            "set": label,
            "pair": idx,
            "task": task,
            "data_seed": d,
            "model_seed": w,
        }
        spec = base | {
            "task": task,
            "seed": d,
            "boundary": "fit",
            "inference": "resident",
        }
        if d != w:
            spec["model_seed"] = w
        for n in reversed(plan["steps"]):
            request = spec | {"steps": n}
            with cfg.process(
                [program.resolve(), json.dumps(request), "--serve"]
            ) as worker:
                header = cfg.require_host_result(cfg.read(worker))
                cfg.check_build(header, "cpu", True)
                cfg.check_spec(header, request)
                problem = header["problem"]
                if ("model_seed" in problem["spec"]) != (d != w):
                    raise ValueError("unexpected model seed in worker response")
                # Changing only the initialization must preserve every sample.
                inputs = problem | {
                    "spec": {
                        k: v for k, v in problem["spec"].items() if k != "model_seed"
                    }
                }
                verify_prefix(replays.setdefault(d, inputs), inputs, n)
                if weights.setdefault(w, header["weights"]) != header["weights"]:
                    raise ValueError("initial weights changed across replays")
                before = observe(worker, problem, "infer")
                after = observe(worker, problem, "train")
                check_change(worker, before, after)
            if n == plan["steps"][-1]:
                initial = before
                losses = after[3]
                record.update({f"{k}_0": v for k, v in initial[0].items()})
            elif initial != before or losses[:n] != after[3]:
                raise ValueError("initial prediction or loss prefix changed")
            record.update({f"{k}_{n}": v for k, v in after[0].items()})
        yield record
    a, b = weights
    if weights[a] == weights[b] or replays[a]["samples"] == replays[b]["samples"]:
        raise ValueError("expected two distinct datasets and weight vectors")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path, help="patched CPU release build")
    args = cli.parse_args()
    plan = design()
    args.workers = plan["workers"]
    args.jax = False
    metadata = cfg.configure(args, cuda=False)
    print("Program SHA-256", metadata["program_sha256"], file=sys.stderr)
    rows = []
    for block in blocks(plan):
        rows.extend(run_block(args.program, plan, block))
        print("Completed trajectories", len(rows), file=sys.stderr)
    cfg.check_programs(metadata, args)
    writer = csv.DictWriter(sys.stdout, fieldnames=columns(plan), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
