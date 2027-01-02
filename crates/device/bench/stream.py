"""Time one complete online decision with a frozen network, without JAX.

Rebuild the network, replay histories with cached weights, or advance one
frame from an immutable prefix. All three routes perform fresh MCTS and
read back all six fields. NumPy is only needed by this benchmark.
"""

import argparse

import numpy as np
from _timing import compare_calls, milliseconds
from arbolearn_native import Latent, LatentNetwork
from latent import generate


def histories(weights, rows, steps):
    """Create aligned histories, a prefix, and final updates for every lane."""
    n = len(rows)
    a = weights["actions"]
    rng = np.random.default_rng(31415)
    features = rng.normal(size=(n, steps, weights["features"])).astype(np.float32)
    full = []
    prefix = []
    updates = []
    for i, row in enumerate(rows):
        history = [
            ((i + t) % a, (i - t) * 0.0001, observation)
            for t, observation in enumerate(features[i])
        ]
        full.append(dict(row, history=history))
        prefix.append(dict(row, history=history[:-1]))
        updates.append({"step": history[-1], "actions": row["actions"]})
    return full, prefix, updates


def compare(args, hidden):
    weights, rows = generate(hidden, args.batch)
    full, prefix, updates = histories(weights, rows, args.steps)
    settings = {
        "weights": weights,
        "gamma": 0.95,
        "workers": args.workers,
        "cuda": args.cuda,
    }
    elapsed, net = milliseconds(lambda: LatentNetwork(**settings))
    before = net.prepare(prefix)
    roots = list(range(args.batch))

    def search(model):
        return model.search(
            roots,
            budget=args.budget,
            max_depth=args.depth,
            trace_decay=args.trace_decay,
            arrays=True,
        )

    calls = [
        ("Rebuild", lambda: search(Latent(full, **settings))),
        ("Replay", lambda: search(net.prepare(full))),
        ("Advance", lambda: search(before.advance(updates))),
    ]
    # Both replay paths use the same exact histories as advance. Require exact
    # agreement even for the floating fields on this device and schedule.
    compare_calls(
        f"history {args.steps}, hidden {hidden}", calls, elapsed, args.repeat, atol=0.0
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--widths", nargs="+", type=int, default=[32, 128])
    cli.add_argument("--batch", type=int, default=256)
    cli.add_argument("--steps", type=int, default=16)
    cli.add_argument("--budget", type=int, default=8)
    cli.add_argument("--depth", type=int, default=4)
    cli.add_argument("--trace-decay", type=float, default=1.0)
    cli.add_argument("--cuda", type=int)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--repeat", type=int, default=7)
    args = cli.parse_args()
    if (
        min(args.workers, args.steps, args.batch, args.depth, args.repeat, *args.widths)
        < 1
    ):
        cli.error("expected positive sizes")
    if args.budget < 0 or not 0 <= args.trace_decay <= 1:
        cli.error("expected a nonnegative budget and trace decay in [0, 1]")
    if args.cuda is not None and (args.cuda < 0 or args.workers != 1):
        cli.error("use a nonnegative CUDA index and one worker on CUDA")
    device = (
        f"CPU with {args.workers} {'worker' if args.workers == 1 else 'workers'}"
        if args.cuda is None
        else f"CUDA {args.cuda}"
    )
    print(
        f"Rust {device}, one step and search, setup reports network creation only",
        flush=True,
    )
    for width in args.widths:
        compare(args, width)


if __name__ == "__main__":
    main()
