"""Prespecified process-isolated confirmation on one device and one sealed panel."""

import argparse
import hashlib
import json
from pathlib import Path

from panel import build, measure, setup
from screen import JAX, seeds

SIZE = 12
BLOCK = 41
FIXED = (
    "--first-operation",
    "train",
    "--fresh-pairs",
    "--isolate-workers",
    "--warmup-ms",
    "800",
    "--warmup",
    "3",
    "--check-trace",
    "--diagnostics",
)


def schedule(key):
    for i, seed in enumerate(seeds(key, SIZE)):
        for peer in (("jax", "stock") if i % 2 == 0 else ("stock", "jax")):
            yield f"{i:02}-{peer}", seed, peer


def confirm(out, target, key):
    setup(out, target)
    (out / "key.sha256").write_text(hashlib.sha256(key).hexdigest() + "\n")
    jobs = list(schedule(key))
    build(out, target, ("stock", "lt"))
    failures = []
    for name, seed, peer in jobs:
        flags = JAX["unroll"] if peer == "jax" else ("--reference", target / "stock")
        if not measure(
            out,
            target / "lt",
            name,
            extra=(*FIXED, *flags),
            seeds=(seed,),
            repeat=BLOCK,
            blocks=2,
        ):
            failures.append(name)
        (out / "failures.json").write_text(json.dumps(failures))
    if failures:
        raise RuntimeError(f"incomplete comparisons or failed checks {failures}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("--key", type=Path, default=Path("trial.key"))
    args = cli.parse_args()
    confirm(args.out.resolve(), args.target.resolve(), args.key.read_bytes())
