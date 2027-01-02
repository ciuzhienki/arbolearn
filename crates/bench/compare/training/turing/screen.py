"""Change only the Adam convention on the original case, then screen fixed alternatives."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from panel import HERE, build, call, measure, setup

JAX = {
    "matched": ("--jax-powi",),
    "unroll": ("--jax-powi", "--jax-unroll", "8"),
    "compact": ("--jax-powi", "--jax-compact"),
    "static": ("--jax-powi", "--jax-static"),
}
FLAGS = ("--cuda", "--workers", "2", "--engine", "graph", "--inference", "graph")
WIDTHS = ("--steps", "64", "--hidden", "64", "--batch", "64")


def seeds(key, size):
    if len(key) != 32:
        raise ValueError("expected a 32-byte key")
    values = [
        int.from_bytes(hashlib.sha256(key + i.to_bytes(4, "big")).digest()[:4], "big")
        for i in range(size)
    ]
    if len(set(values)) != size or 41 in values:
        raise ValueError("repeated seed")
    return values


def trace(out, program):
    """Record a single full input plus model snapshots outside the timing comparison."""
    sys.path.insert(0, str(HERE.parent))
    import control
    import control_config as cc
    from control_options import options

    args = options([str(program), *FLAGS, *WIDTHS, "--task", "inventory"])
    build_info = cc.configure(args, cuda=True)
    args.cubecl_environments = build_info["cubecl_environments"]
    spec = cc.settings(args, "inventory", "double", 41)
    record = {}
    for name in ("rust", "native", "matched"):
        args.jax_powi = name == "matched"
        worker = "rust" if name == "rust" else "jax"
        with control.command(worker, spec, args) as process:
            meta = control.header(
                process, worker, spec, args, record.get("rust", {}).get("input")
            )
            fit = cc.call(process, {"train": 1})
            model = cc.call(process, "verify")
            record[name] = {"input": meta, "fit": fit, "model": model}
    (out / "trace.json").write_text(json.dumps(record, allow_nan=False))


def screen(out, target, key):
    setup(out, target)
    build(out, target, ("stock", "lt"))
    errors = []
    if not call(
        out, "capture", [sys.executable, "-B", __file__, out, target, "--capture"]
    ):
        errors.append("capture")
    for arm in ("stock", "lt"):
        for kind, flags in (("native", ()), ("matched", JAX["matched"])):
            name = f"original-{arm}-{kind}"
            if not measure(out, target / arm, name, extra=flags):
                errors.append(name)
    if not measure(
        out,
        target / "lt",
        "original-direct",
        extra=("--reference", target / "stock", "--check-trace"),
    ):
        errors.append("original-direct")

    validation = seeds(key, 2)
    (out / "key.sha256").write_text(hashlib.sha256(key).hexdigest() + "\n")
    for kind in ("compact", "unroll", "static", "matched"):
        name = "screen-" + kind
        if not measure(
            out,
            target / "lt",
            name,
            extra=JAX[kind],
            seeds=validation,
            repeat=15,
            blocks=6,
        ):
            errors.append(name)
    for name, fields in [
        ("irregular", {"batch": 17, "steps": 35, "hidden": 31}),
        ("dqn", {"method": "dqn"}),
    ]:
        if not measure(
            out,
            target / "lt",
            name,
            extra=JAX["matched"],
            seeds=validation,
            repeat=15,
            blocks=6,
            **fields,
        ):
            errors.append(name)
    (out / "errors.json").write_text(json.dumps(errors))
    if errors:
        raise RuntimeError(f"failed checks or comparisons {errors}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("--key", type=Path, default=Path("trial.key"))
    cli.add_argument("--capture", action="store_true")
    args = cli.parse_args()
    if args.capture:
        trace(args.out.resolve(), args.target.resolve() / "lt")
    else:
        screen(args.out.resolve(), args.target.resolve(), args.key.read_bytes())
