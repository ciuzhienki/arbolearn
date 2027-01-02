"""Drive Rust ModelSearch from a single trained Othello evaluator on a CPU or GPU.

Pass --record FILE to use a network trained in Rust. That path needs only NumPy.
"""

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from host_model import Resident, Sample, exchange


def recorded(argv):
    """Find --record first, since the options for a new fit come from a module that needs JAX."""
    cli = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    cli.add_argument("--record", type=Path)
    return cli.parse_known_args(argv)[0].record is not None


def check_handles(args, fail):
    for batch in args.batches:
        rows = args.rows or batch * max(args.packets)
        if batch * (args.budget + 1) + rows - 1 > np.iinfo(np.int32).max:
            fail("state handles must fit in int32")


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument(
        "--record",
        type=Path,
        help="use the final weights and holdout of a Rust --benchmark-packed record, "
        "on the CPU with NumPy and without JAX",
    )
    record = recorded(argv)
    if record:
        cli.add_argument("device", nargs="?", choices=["cpu"], default="cpu")
        cli.add_argument(
            "--batches",
            type=int,
            nargs="+",
            help="tree counts that divide the recorded holdout, defaults to all of it",
        )
        cli.add_argument("--repeat", type=int, default=3)
        cli.add_argument(
            "--compare-rust",
            type=Path,
            metavar="OTHELLO",
            help="compare each choice and visit row with the Rust othello example",
        )
    else:
        import neural_bench as neural

        neural.dataset_options(cli)
        cli.add_argument(
            "--compare",
            action="store_true",
            help="also time search entirely on the same device",
        )
    cli.add_argument(
        "--repeats",
        dest="repeat",
        type=int,
        default=argparse.SUPPRESS,
        help="same as --repeat",
    )
    cli.add_argument(
        "--binary",
        type=Path,
        default=Path("target/release/recurrent"),
        help="compiled Rust driver from cargo build --release -p arbolearn-bench --bin recurrent",
    )
    cli.add_argument("--budget", type=int, default=128)
    cli.add_argument("--packets", type=int, nargs="+", default=[1])
    cli.add_argument(
        "--rows",
        type=int,
        help="max recurrent batch size, defaults to trees times packet",
    )
    args = cli.parse_args(argv)
    if not record:
        neural.check_options(cli, args)
    elif min(args.budget, args.repeat, *(args.batches or [1])) < 1:
        cli.error("all counts must be positive")
    if min(args.packets) < 1 or (args.rows is not None and args.rows < 1):
        cli.error("packet and row limits must be positive")
    if args.batches:
        check_handles(args, cli.error)
    return args


def verify(actions, visits, legal, budget):
    if np.any(actions < 0) or np.any(actions >= legal.shape[-1]):
        raise RuntimeError("action outside the board")
    if not legal[np.arange(len(actions)), actions].all():
        raise RuntimeError("illegal move")
    if visits.shape != legal.shape or np.any(visits[~legal]):
        raise RuntimeError("visited an illegal action")
    if np.any(visits < 0) or np.any(visits.sum(-1) != budget):
        raise RuntimeError("wrong visit count")


def report(name, samples, best, legal, budget, batch, **metrics):
    times = [s.elapsed for s in samples]
    moves = np.concatenate([s.actions for s in samples]).reshape(-1, len(best))
    counts = np.concatenate([s.visits for s in samples]).reshape(-1, *legal.shape)
    for a, v in zip(moves, counts, strict=True):
        verify(a, v, legal, budget)
    if not np.all(moves == moves[0]) or not np.all(counts == counts[0]):
        raise RuntimeError(f"{name} changed repeated decisions or visits")
    optimal = best[np.arange(len(best)), moves[0]].sum()
    tail = sorted(times)[math.ceil(0.95 * len(times)) - 1]
    print(
        f"{name} batch={batch} budget={budget} samples={len(times)} "
        f"decisions/s={moves.size / sum(times):.2f} "
        f"p50_ms={statistics.median(times) * 1000:.2f} p95_ms={tail * 1000:.2f} "
        f"optimal={optimal}/{len(best)}",
        *(f"{k}={v}" for k, v in metrics.items()),
        flush=True,
    )
    return moves[0], counts[0]


def compile_search(params, roots, budget):
    import jax
    import neural_bench as neural
    from arbolearn_jax import search

    @jax.jit
    def decide(weights, state):
        result = search(
            neural.prediction(weights, state),
            weights,
            jax.random.key(0),
            neural.recurrent,
            budget=budget,
        )
        return result.action, result.visits

    fn = decide.lower(params, roots).compile()
    jax.block_until_ready(fn(params, roots))
    return fn


def on_device(fn, params, state):
    start = time.perf_counter()
    moves, visits = fn(params, state)
    actions = np.asarray(moves)
    counts = np.asarray(visits)
    return Sample(time.perf_counter() - start, 0.0, 0, 0, actions, counts)


def measure(
    args, params, states, best, legal, batch, packet, baseline=None, resident=Resident
):
    rows = args.rows or batch * packet
    device = resident(params, states[0], args.budget, rows)
    cmd = [args.binary.resolve(), *map(str, (batch, args.budget, packet, rows))]
    direct, samples = [], []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as driver:
        warmup = exchange(driver, device, states[0])
        verify(warmup.actions, warmup.visits, legal[:batch], args.budget)
        # Alternate the order so neither run always gets the warmed accelerator.
        for i, state in enumerate(states * args.repeat):
            if baseline is not None and i % 2 == 0:
                direct.append(on_device(baseline, params, state))
            samples.append(exchange(driver, device, state))
            if baseline is not None and i % 2:
                direct.append(on_device(baseline, params, state))
    if driver.returncode:
        raise subprocess.CalledProcessError(driver.returncode, cmd)
    calls = sum(s.calls for s in samples)
    requested = sum(s.rows for s in samples)
    if baseline is not None:
        reference = report(
            "arbolearn_jax",
            direct,
            best,
            legal,
            args.budget,
            batch,
            temp_bytes=getattr(baseline.memory_analysis(), "temp_size_in_bytes", None),
        )
    total = sum(s.elapsed for s in samples)
    moves, visits = report(
        "ModelSearch",
        samples,
        best,
        legal,
        args.budget,
        batch,
        packet=packet,
        row_limit=rows,
        recurrent_calls=calls,
        recurrent_rows=requested,
        fill=f"{requested / max(calls * rows, 1):.3f}",
        inference_pct=f"{100 * sum(s.inference for s in samples) / total:.1f}",
        pool_bytes=device.pool_bytes,
        temp_bytes=device.temp_bytes,
    )
    if baseline is not None:
        differences("vs_device", moves, visits, reference)
    return moves, visits


def differences(name, moves, visits, reference):
    action_diff = np.count_nonzero(moves != reference[0])
    visit_diff = np.count_nonzero(np.any(visits != reference[1], axis=-1))
    print(
        f"{name} different_moves={action_diff}/{len(moves)} "
        f"different_visit_rows={visit_diff}/{len(moves)}",
        flush=True,
    )


def rust_trace(args, batch, packet, legal):
    """Run outside the timing loop, using the same order, masks, and visit budget."""
    rows = args.rows or batch * packet
    result = subprocess.run(
        [
            args.compare_rust.resolve(),
            "--trace-training",
            args.record,
            *map(str, (batch, args.budget, packet, rows)),
        ],
        stdout=subprocess.PIPE,
        check=True,
    )
    trace = json.loads(result.stdout)
    moves, visits = (np.asarray(trace[key]) for key in ("actions", "visits"))
    if (
        moves.shape != (len(legal),)
        or visits.shape != legal.shape
        or not np.issubdtype(moves.dtype, np.integer)
        or not np.issubdtype(visits.dtype, np.integer)
        or np.any(visits > args.budget)
    ):
        raise ValueError("invalid Rust decision trace")
    verify(moves, visits, legal, args.budget)
    return moves, visits


def run_record(args):
    sys.path.append(str(Path(__file__).resolve().parents[1] / "training"))
    import host_numpy

    params, roots, best = host_numpy.load_holdout(args.record)
    count = len(best)
    args.batches = args.batches or [count]
    if any(count % batch for batch in args.batches):
        raise SystemExit(f"each batch size must divide the recorded holdout of {count}")
    check_handles(args, sys.exit)
    for batch in args.batches:
        states = [roots.select(slice(i, i + batch)) for i in range(0, count, batch)]
        for packet in args.packets:
            moves, visits = measure(
                args,
                params,
                states,
                best,
                roots.legal,
                batch,
                packet,
                resident=host_numpy.Resident,
            )
            if args.compare_rust:
                trace = rust_trace(args, batch, packet, roots.legal)
                differences("vs_rust", moves, visits, trace)


def run_fit(args):
    try:
        import jax
        import neural_bench as neural

        params, _, test, best, _, _ = neural.fit_network(args)
    except ImportError as error:
        raise SystemExit(f"{error}. Use --record FILE to run without JAX") from error
    legal = np.asarray(test.legal_action_mask)
    for batch in args.batches:
        states = [
            jax.tree.map(lambda x, i=i, end=i + batch: x[i:end], test)
            for i in range(0, args.holdout, batch)
        ]
        jax.block_until_ready((params, states))
        baseline = (
            compile_search(params, states[0], args.budget) if args.compare else None
        )
        for packet in args.packets:
            measure(args, params, states, best, legal, batch, packet, baseline)


def main():
    args = parse_args()
    if not args.binary.is_file():
        raise SystemExit(
            f"missing Rust driver {args.binary}, build it with cargo first"
        )
    if args.record:
        run_record(args)
    else:
        run_fit(args)


if __name__ == "__main__":
    main()
