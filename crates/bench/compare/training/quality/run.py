"""Replay the short CUDA control comparison for longer. Measure quality only."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
SHORT = TRAINING / "supervised/controls/guard/control"
sys.path[:0] = [str(TRAINING), str(SHORT)]

import control_config as cfg
import qa_rolling as qa
from control_metrics import ATOL, RTOL

STEPS = 1024
SEEDS = 6
PEERS = ("jax", "controls")


def gap(a, b):
    errors = [abs(x - y) for x, y in zip(a, b, strict=True)]
    outside = [
        i
        for i, (e, y) in enumerate(zip(errors, b, strict=True))
        if e > ATOL + RTOL * abs(y)
    ]
    return {
        "max_abs": max(errors),
        "first": outside[0] if outside else None,
        "outside": len(outside),
        "total": len(errors),
    }


def targets(problem):
    values = {(s["state"], s["action"]): s["target"] for s in problem["samples"]}
    return [[values[s, a] for a in problem["legal"][s]] for s in problem["live"]]


def fit(worker, fixture):
    replay = cfg.call(worker, {"train": 1})
    weights = cfg.call(worker, "verify")
    qa.finite(replay["losses"], STEPS)
    for values, actions in zip(replay["values"], fixture["legal"], strict=True):
        qa.finite(values, len(actions))
    for key in ("online", "target"):
        qa.finite(weights[key], fixture["size"])
    return {
        "losses": replay["losses"],
        "values": replay["values"],
        "weights": {
            k: hashlib.sha256(qa.bits(weights[k])).hexdigest()
            for k in ("online", "target")
        },
    }, weights


def trial(program, short):
    spec = short | {"steps": STEPS}
    with cfg.process(
        ["q_control", json.dumps(spec, sort_keys=True), "--serve"], executable=program
    ) as rust:
        data = cfg.read(rust)
        fixture = qa.validate_header(data, spec)
        problem = data["problem"]
        prefix = {k: v for k, v in problem.items() if k != "spec"}
        prefix["samples"] = problem["samples"][: short["steps"] * short["batch"]]
        initial = cfg.call(rust, {"infer": 1})["values"]
        out = {
            "spec": spec,
            "fixture": fixture,
            "prefix": qa.digest(prefix),
            "initial": initial,
            "optimal": targets(problem),
        }
        reference, weights = fit(rust, fixture)
        out["rust"] = reference
        for peer in PEERS:
            controls = peer == "controls"
            with cfg.process([sys.executable, "-B", cfg.JAX_WORKER]) as jax:
                setup = cfg.call(
                    jax, data | {"jax_powi": controls, "jax_controls": controls}
                )
                cfg.check_build(setup, "gpu", False)
                qa.require(
                    setup["jax_controls"] == controls and setup["defer_losses"],
                    "JAX settings",
                )
                model, params = fit(jax, fixture)
                model["jax"] = setup["jax"]
            model["gap"] = {
                "losses": gap(reference["losses"], model["losses"]),
                "values": gap(qa.flat(reference["values"]), qa.flat(model["values"])),
                **{k: gap(weights[k], params[k]) for k in ("online", "target")},
            }
            model["change"] = cfg.call(
                rust, {"compare": [model["values"], reference["values"]]}
            )
            out[peer] = model
        scores = {k: out[k] for k in ("initial", "optimal")}
        scores.update({k: out[k]["values"] for k in ("rust", *PEERS)})
        out["quality"] = {
            k: cfg.call(rust, {"score": values}) for k, values in scores.items()
        }
        return out


def meta(program):
    sources = [
        Path(__file__),
        Path(qa.__file__),
        cfg.JAX_WORKER,
        Path(cfg.__file__),
        TRAINING / "control_groups.py",
        TRAINING / "control_profiling.py",
        TRAINING / "control_metrics.py",
    ]
    return {
        "gpu": qa.gpu(),
        "program": cfg.binary_id(program),
        "inputs": {f.name: cfg.binary_id(f) for f in sources},
        "steps": STEPS,
        "seeds": SEEDS,
        "rtol": RTOL,
        "atol": ATOL,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("file", type=Path)
    args = cli.parse_args()
    binary = args.program.resolve(strict=True)
    identity = meta(binary)
    with args.file.open("xb") as stream:
        stream.write(qa.encoded(identity) + b"\n")
        for spec, _ in qa.panel(SEEDS):
            print(spec["task"], spec["method"], spec["seed"], flush=True)
            row = trial(binary, spec)
            stream.write(qa.encoded(row) + b"\n")
            stream.flush()
        qa.require(meta(binary) == identity, "changed sources or device")


if __name__ == "__main__":
    main()
