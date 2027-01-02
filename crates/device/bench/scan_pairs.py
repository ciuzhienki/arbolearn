"""Compare Rust CPU trace scans with one shared Python wrapper.

Pass two extension files, or the same file twice for an A/A control. Both
processes use the same logical CPU for the entire scan. After a warmup block
per worker, alternate AB and BA in blocks of four calls. Each CSV row pools at
least 40 timed calls per worker. Ratios divide after by before for the median
and nearest-rank P95. Blocks share processes and are descriptive only.

With --fresh-pairs N each pair runs the full selection in new processes.
The pair and order columns identify the pair and which worker starts first
(A is before, B is after). Summarize one ratio per pair for each case.
The n_each column counts calls within a worker, regardless of pair order.

Stream and path calls read the inputs. Ordinary and compensated calls reuse
frozen columns. First calls also create and discard a fresh batch, including
any lazy initialization on the first ordinary scan. All timings include result
allocation and the NumPy view. Imports, input generation, IPC, and checks
are outside the timer. Maximum absolute errors against the NumPy oracle include warmup.
Every call must agree within 2e-12.
"""

import argparse
import csv
import hashlib
import importlib
import importlib.machinery
import importlib.util
import multiprocessing
import os
import re
import statistics
import sys
import time
import types
from contextlib import contextmanager
from functools import partial
from pathlib import Path

SEED = 21423
BLOCK = 4
SHAPES = [(4096, 1), (256, 8), (256, 128), (512, 512)]
WRAPPER = Path("crates/device/python/python/arbolearn_native")


def load_api(workspace, library):
    # Load only the checkout's return functions and the requested Rust extension.
    if "arbolearn_native" in sys.modules:
        raise RuntimeError("worker already imported arbolearn_native")
    package = sys.modules["arbolearn_native"] = types.ModuleType("arbolearn_native")
    package.__path__ = [str(workspace / WRAPPER)]
    name = "arbolearn_native._native"
    loader = importlib.machinery.ExtensionFileLoader(name, str(library))
    spec = importlib.util.spec_from_file_location(name, library, loader=loader)
    native = sys.modules[name] = importlib.util.module_from_spec(spec)
    loader.exec_module(native)
    return importlib.import_module("arbolearn_native._returns")


def cases(api, shape, continuous):
    import numpy as np
    from _traces import oracle

    gamma, decay = oracle.GAMMA, oracle.DECAY
    advantages = {"trace_decay": decay, "arrays": True}
    run = {"gamma": gamma, **advantages}

    def frozen(name, prepare, expected, *, centered=False, planes=None):
        options = advantages if centered else run
        batch = prepare()
        if planes is not None and batch.input_bytes != planes * r.nbytes:
            raise AssertionError((planes, r.nbytes, batch.input_bytes))

        def first():
            return prepare().run(compensated=False, **options)

        yield name + ".first", first, expected
        for precise in (False, True):
            label = name + (".compensated" if precise else ".ordinary")
            yield label, partial(batch.run, compensated=precise, **options), expected

    inputs = oracle.state_inputs(*shape, continuous, seed=SEED)
    r, d, v, nxt, pi, mu, cuts = inputs
    for name in ("vtrace", "gae", "td_lambda"):
        centered = name == "gae"
        policy = {"target": pi, "behavior": mu} if name == "vtrace" else {}
        expected = oracle.state_returns(
            r, d, v, nxt, policy.get("target", mu), mu, cuts, centered=centered
        )
        scan = api.gae if centered else api.vtrace
        direct = partial(scan, r, d, v, nxt, cuts=cuts, workers=1, **policy, **run)
        yield name + ".stream", direct, expected
        prepare = (
            partial(api.AdvantageBatch, r, d, v, nxt, cuts=cuts, gamma=gamma)
            if centered
            else partial(api.TraceBatch.vtrace, r, d, v, nxt, cuts=cuts, **policy)
        )
        yield from frozen(name, prepare, expected, centered=centered)
    td = partial(
        api.vtrace,
        r,
        d,
        v,
        nxt,
        cuts=cuts,
        gamma=gamma,
        trace_decay=0.0,
        arrays=True,
        workers=1,
    )
    yield "td0.stream", td, r + gamma * d * nxt

    # Action columns refer to t + 1. A cut keeps its bootstrap but drops the trace.
    target = np.where(cuts[:-1], 0.0, pi[1:])
    args = r, d, nxt, v[1:], target
    expected = oracle.action_returns(*args, behavior=mu[1:])
    direct = partial(api.off_policy_returns, *args, behavior=mu[1:], **run)
    yield "retrace.stream", direct, expected
    yield from frozen(
        "retrace", partial(api.TraceBatch, *args, behavior=mu[1:]), expected
    )

    # The extra columns cancel at this decay, as in vtrace.compare_edges.
    zero = np.zeros_like(r)
    one = np.ones_like(r[:-1])
    independent = zero.copy()
    independent[:-1] = decay
    expected = oracle.action_returns(r, d, zero, zero[:-1], one)
    for count, prepare in (
        (2, partial(api.TraceBatch.from_edges, r, d)),
        (4, partial(api.TraceBatch, r, d, zero, zero[:-1], one)),
        (5, partial(api.TraceBatch, r, d, independent, one, one)),
    ):
        yield from frozen(f"edges{count}", prepare, expected, planes=count)

    if not continuous:
        inputs = oracle.state_inputs(*shape, True, seed=SEED)
    r, d, v, nxt, pi, mu, _ = inputs
    path = np.concatenate((v, nxt[-1:]))
    scan = partial(api.vtrace, r, d, path, target=pi, behavior=mu, workers=1, **run)
    yield "vtrace.path", scan, oracle.state_returns(*inputs, centered=False)


def check_edges(api):
    import numpy as np

    # Check cancellation and a cut against the exact result in crates/device/tests/edges.rs.
    m = float(2**54)
    edge = api.TraceBatch.from_edges(
        np.array([[-m, -m], [m, m], [1.0, 1.0]]),
        np.array([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
    )
    np.testing.assert_array_equal(
        edge.run(arrays=True, compensated=True), [[1.0, 0.0], [m, m], [1.0, 1.0]]
    )


def measure(pipe, args, library):
    os.sched_setaffinity(0, {args.cpu})
    from _timing import milliseconds
    from _traces.oracle import Agreement

    api = load_api(args.workspace, library)
    check_edges(api)
    for shape in args.shape:
        for name, run, expected in cases(api, shape, args.continuous):
            if not args.match.search(name):
                continue
            check = Agreement(expected)
            pipe.send((*shape, name))
            while pipe.recv():
                samples = []
                for _ in range(BLOCK):
                    ms, actual = milliseconds(run)
                    check(actual)
                    samples.append(ms)
                    del actual
                pipe.send((samples, check.max_error))
    pipe.send(None)


@contextmanager
def worker(args, library):
    # Use fresh interpreters even when both arguments point to the same file.
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    job = context.Process(target=measure, args=(child, args, library))
    job.start()
    child.close()
    try:
        yield parent
        job.join(args.timeout)
        if job.is_alive():
            raise TimeoutError("scan worker did not exit")
        if job.exitcode:
            raise RuntimeError(f"scan worker exited with code {job.exitcode}")
    finally:
        parent.close()
        if job.is_alive():
            job.kill()
        job.join()
        job.close()


def receive(pipe, timeout):
    if timeout is not None and not pipe.poll(timeout):
        raise TimeoutError("scan worker did not reply")
    return pipe.recv()


def compare(args, pipes, reverse):
    from _timing import balanced, p95

    seen = False
    while True:
        case, other = (receive(pipe, args.timeout) for pipe in pipes)
        if case != other:
            raise ValueError(f"mismatched cases {case} and {other}")
        if case is None:
            if not seen:
                raise ValueError("no matching cases")
            return
        seen = True
        times = [[], []]
        errors = [0.0, 0.0]
        for pipe in pipes:
            pipe.send(True)
            receive(pipe, args.timeout)  # Warm both before the shared budget.
        start = time.monotonic()
        while len(times[0]) < 40 or time.monotonic() - start < args.seconds_per_case:
            for order in (1, 2):
                for i in balanced([0, 1], order):
                    pipes[i].send(True)
                    samples, errors[i] = receive(pipes[i], args.timeout)
                    times[i].extend(samples)
        for pipe in pipes:
            pipe.send(False)
        # Restore the command-line direction after a BA run.
        if reverse:
            times.reverse()
            errors.reverse()
        a, b = map(statistics.median, times)
        x, y = map(p95, times)
        yield [*case, len(times[0]), a, b, b / a, x, y, y / x, *errors]


def scan(args):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    columns = [
        "steps",
        "lanes",
        "case",
        "n_each",
        "before_ms",
        "after_ms",
        "ratio",
        "before_p95_ms",
        "after_p95_ms",
        "ratio_p95",
        "before_max_abs",
        "after_max_abs",
    ]
    if args.fresh_pairs:
        columns.extend(["pair", "order"])
    writer.writerow(columns)
    for index in range(args.fresh_pairs or 1):
        reverse = index % 2 == 1
        a, b = args.before, args.after
        first, second = (b, a) if reverse else (a, b)
        with worker(args, first) as left, worker(args, second) as right:
            for row in compare(args, (left, right), reverse):
                if args.fresh_pairs:
                    row.extend([index + 1, "BA" if reverse else "AB"])
                writer.writerow(row)
                sys.stdout.flush()


def parse_args(argv=None):
    cli = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Use .first, .ordinary, or .compensated with vtrace, gae, td_lambda,\n"
            "retrace, edges2, edges4, and edges5. The first four and td0 also\n"
            "support .stream. Use vtrace.path for a single path."
        ),
    )
    cli.add_argument("--workspace", type=Path, default=Path.cwd(), help="checkout root")
    cli.add_argument("--before", type=Path, required=True, help="baseline extension")
    cli.add_argument("--after", type=Path, required=True, help="candidate extension")
    cli.add_argument("--cpu", type=int, help="logical CPU, default first allowed")
    cli.add_argument("--shape", type=int, nargs=2, action="append", metavar=("T", "B"))
    cli.add_argument("--match", default="", help="regular expression on case names")
    cli.add_argument(
        "--fresh-pairs",
        type=int,
        metavar="N",
        help="run N fresh process pairs, alternating AB and BA (even N balances order)",
    )
    cli.add_argument(
        "--timeout",
        type=float,
        metavar="SECONDS",
        help="limit each worker reply, including setup, and worker exit (default none)",
    )
    cli.add_argument(
        "--continuous",
        action="store_true",
        help="use unit discounts with no internal cuts (the T+1 path always does)",
    )
    cli.add_argument(
        "--seconds-per-case",
        type=float,
        default=3.0,
        help="minimum wall time per case and pair for both workers, excluding warmup",
    )
    args = cli.parse_args(argv)
    if not hasattr(os, "sched_setaffinity"):
        cli.error("this benchmark needs CPU affinity support")
    allowed = os.sched_getaffinity(0)
    if args.cpu is None:
        args.cpu = min(allowed)
    if args.cpu not in allowed or not 0 <= args.seconds_per_case < float("inf"):
        cli.error("choose an allowed CPU and a finite nonnegative duration")
    if args.fresh_pairs is not None and args.fresh_pairs < 1:
        cli.error("--fresh-pairs must be positive")
    if args.timeout is not None and not 0 < args.timeout < float("inf"):
        cli.error("--timeout must be positive and finite")
    args.shape = args.shape or SHAPES
    if any(t < 2 or b < 1 for t, b in args.shape):
        cli.error("expected at least two steps and one lane")
    try:
        args.match = re.compile(args.match)
    except re.error as exc:
        cli.error(f"invalid --match expression: {exc}")
    args.workspace = args.workspace.resolve()
    if not (args.workspace / WRAPPER / "_returns.py").is_file():
        cli.error("--workspace must contain the arbolearn_native Python wrapper")
    args.before, args.after = args.before.resolve(), args.after.resolve()
    if not args.before.is_file() or not args.after.is_file():
        cli.error("--before and --after must name extension files")
    return args


def main(argv=None):
    args = parse_args(argv)
    for key in ("OPENBLAS", "OMP", "MKL", "NUMEXPR", "BLIS", "RAYON"):
        os.environ[key + "_NUM_THREADS"] = "1"
    sys.path.insert(0, str(args.workspace / "crates/device/bench"))
    import numpy as np

    for library in (args.before, args.after):
        with library.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        print(library, digest, file=sys.stderr)
    print(
        f"python={sys.version.split()[0]} numpy={np.__version__} seed={SEED} "
        f"cpu={args.cpu} block={BLOCK} budget_s={args.seconds_per_case} "
        f"continuous={args.continuous}",
        file=sys.stderr,
    )
    scan(args)


if __name__ == "__main__":
    main()
