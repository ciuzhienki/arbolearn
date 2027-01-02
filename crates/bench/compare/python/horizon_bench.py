"""Measure temporary memory and synchronized runtime at fixed search depths.

Set PYTHONPATH to include python/. With --paired, also expose another copy of the package named original_jax on that path. With --native-only, run the same workloads on CPU through arbolearn_native without importing JAX. This checks every returned field.
"""

import argparse
import statistics
import time
from functools import partial
from typing import NamedTuple

import numpy as np


class Case(NamedTuple):
    actions: int
    candidates: int
    depth: int | None
    budget: int
    chance: bool = False


CASES = (
    Case(65, 16, 1, 800),
    Case(65, 4, 2, 800),
    Case(65, 16, 2, 800),
    Case(4, 3, 2, 512, True),
    Case(4, 3, 3, 512, True),
    Case(4, 2, 2, 512),
    Case(65, 16, None, 128),
)


def workload(xp, prediction, transition, case, batch):
    """Use the same masked actions, latent vectors, and transition rules."""

    def predict(data):
        index, memory = data
        slots = xp.arange(case.actions, dtype=xp.int32)[None, :]
        legal = (slots + index[:, None]) % 5 != 1
        priors = (1 + ((slots * 3 + index[:, None]) % 7)).astype(xp.float32)
        value = ((index % 7) - 3).astype(xp.float32) / 8 + memory[:, 0]
        return prediction(
            data,
            index % 2,
            xp.stack([value, -value], axis=-1),
            legal,
            priors,
            (index % 3 == 0) if case.chance else None,
        )

    def step(data, action):
        index, memory = data
        index = (index * 7 + action + 11) % 512
        memory = memory + (index[:, None].astype(xp.float32) % 16) / 256
        child = predict((index, memory))
        return transition(
            child, xp.zeros_like(child.value), xp.full(index.shape, 0.5, xp.float32)
        )

    root = predict(
        (xp.arange(batch, dtype=xp.int32), xp.zeros((batch, 256), xp.float32))
    )
    return root, step


def build(lib, case, batch, *, variable=False):
    """Use the same masked actions, latent vectors, and keys in each build."""
    import jax
    import jax.numpy as jnp

    root, step = workload(jnp, lib.Prediction, lib.Transition, case, batch)

    def play(params, key, data, action):
        del params, key
        return step(data, action)

    def run(root, key, counts):
        options = {"row_budgets": counts} if variable else {}
        return lib.search(
            root,
            None,
            key,
            play,
            budget=case.budget,
            candidates=case.candidates,
            max_depth=case.depth,
            gumbel_scale=1.0,
            **options,
        )

    key = jax.random.key(12)
    example = jnp.zeros(batch, jnp.int32) if variable else None
    compiled = jax.jit(run).lower(root, key, example).compile()
    memory = getattr(compiled.memory_analysis(), "temp_size_in_bytes", None)

    def invoke(counts=None):
        return jax.block_until_ready(compiled(root, key, counts))

    return invoke, memory


def build_native(case, batch, workers):
    """Build the same synthetic workload on CPU through arbolearn_native."""
    from arbolearn_native import ArrayPrediction, ArrayTransition, Recurrent

    root, step = workload(np, ArrayPrediction, ArrayTransition, case, batch)

    def expand(batch_step):
        return step(batch_step.state, batch_step.action.astype(np.int32))

    model = Recurrent.from_columns(
        root,
        expand,
        chance=case.chance,
        workers=workers,
        structured=True,
    )
    roots = range(batch)
    options = {
        "budget": case.budget,
        "candidates": case.candidates,
        "max_depth": case.depth,
        "gumbel_scale": 1.0,
        "seed": 12,
    }

    def invoke(counts=None):
        return model.search(roots, arrays=True, row_budgets=counts, **options)

    def inspect_tree(counts=None):
        forest = model.search(roots, retain_tree=True, row_budgets=counts, **options)
        return forest.tree_bytes, forest.result(arrays=True)

    return invoke, inspect_tree


def assert_results_equal(left, right, label):
    for field in left._fields:
        if not np.isfinite(np.asarray(getattr(left, field))).all():
            raise AssertionError(f"{label} nonfinite {field}")
        np.testing.assert_array_equal(
            np.asarray(getattr(left, field)),
            np.asarray(getattr(right, field)),
            err_msg=f"{label} {field}",
        )


def diagnose(case, reference, candidate):
    """Require equal decisions and counts. Describe every numeric discrepancy."""
    if reference._fields != candidate._fields:
        raise AssertionError(f"{case} result schema")
    for field in ("action", "visits"):
        np.testing.assert_array_equal(
            np.asarray(getattr(reference, field)),
            np.asarray(getattr(candidate, field)),
            err_msg=f"{case} {field}",
            strict=True,
        )
    print(case, "actions and visits agree")
    visited = np.asarray(reference.visits) > 0
    for field in reference._fields:
        if field in ("action", "visits"):
            continue
        left = np.asarray(getattr(reference, field))
        right = np.asarray(getattr(candidate, field))
        if left.shape != right.shape or left.dtype != right.dtype:
            raise AssertionError(f"{case} incompatible {field}")
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise AssertionError(f"{case} nonfinite {field}")
        delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
        groups = (
            (("visited Q", delta[visited]), ("unvisited Q", delta[~visited]))
            if field == "qvalues"
            else ((field, delta),)
        )
        for name, values in groups:
            print(
                f"{name}: changed {np.count_nonzero(values)}/{values.size}, "
                f"max abs {values.max(initial=0):.9g}"
            )


def measure(case, batch, repeat, modules, *, diagnostic=False):
    jobs = [build(module, case, batch) for module in modules]
    results = [invoke() for invoke, _ in jobs]
    if diagnostic:
        diagnose(case, *results)
        return
    for other in results[1:]:
        for field in results[0]._fields:
            left = np.asarray(getattr(results[0], field))
            right = np.asarray(getattr(other, field))
            if field == "qvalues":
                known = np.asarray(results[0].visits) > 0
                # Only the last reduction for unvisited slots can round differently. Report the discrepancy even when it fits the error bound.
                difference = np.abs(left[~known] - right[~known]).max(initial=0)
                print(f"maximum unvisited Q difference {difference:.3g}")
                np.testing.assert_allclose(
                    left[~known], right[~known], rtol=0, atol=np.finfo(np.float32).eps
                )
                left, right = left[known], right[known]
            np.testing.assert_array_equal(left, right, err_msg=f"{case} {field}")

    samples = [[] for _ in jobs]
    for i in range(repeat):
        order = range(len(jobs))
        for k in reversed(order) if i % 2 else order:
            start = time.perf_counter()
            jobs[k][0]()
            samples[k].append(time.perf_counter() - start)

    print(case)
    for module, (_, memory), timings in zip(modules, jobs, samples, strict=True):
        name = module.__name__
        median = 1000 * statistics.median(timings)
        print(f"{name} {median:.3f} ms, {memory} temporary bytes", flush=True)


def measure_native(case, batch, repeat, workers):
    invoke, inspect_tree = build_native(case, batch, workers)
    first = invoke()
    np.testing.assert_array_equal(
        first.visits.sum(-1), np.full(batch, case.budget, np.int32)
    )
    assert_results_equal(first, invoke(), f"{case} repeat")
    tree_bytes, retained = inspect_tree()
    assert_results_equal(first, retained, f"{case} retained")
    del retained

    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        invoke()
        samples.append(time.perf_counter() - start)

    print(case)
    median = 1000 * statistics.median(samples)
    print(
        f"arbolearn_native {median:.3f} ms, {tree_bytes} bytes retained by the tree",
        flush=True,
    )


def measure_rows(case, batch, repeat, *, native=False, workers=1):
    """Vary only the budgets, reusing one compiled executable or native model."""
    full = case.budget
    half = full // 2
    if native:
        xp = np
        variable, inspect_tree = build_native(case, batch, workers)
        fixed = variable
    else:
        import arbolearn_jax
        import jax.numpy as jnp

        xp = jnp
        fixed, static_bytes = build(arbolearn_jax, case, batch)
        variable, row_bytes = build(arbolearn_jax, case, batch, variable=True)
    counts = {
        "fixed": None,
        "full": xp.full(batch, full, xp.int32),
        "half": xp.full(batch, half, xp.int32),
        "mixed": xp.array([0, half, full, half], xp.int32)[xp.arange(batch) % 4],
        "empty": xp.zeros(batch, xp.int32),
    }
    jobs = {"fixed": fixed}
    for name, visits in counts.items():
        if visits is not None:
            jobs[name] = partial(variable, visits)
    results = {name: run() for name, run in jobs.items()}
    for name, result in results.items():
        visits = counts[name] if name != "fixed" else counts["full"]
        np.testing.assert_array_equal(result.visits.sum(-1), visits)
    assert_results_equal(results["fixed"], results["full"], str(case))
    for field in results["fixed"]._fields:
        actual = np.asarray(getattr(results["mixed"], field))
        for name in ("empty", "half", "full"):
            mask = np.asarray(counts["mixed"] == counts[name])
            expected = np.asarray(getattr(results[name], field))
            np.testing.assert_array_equal(actual[mask], expected[mask], err_msg=field)
    if native:
        assert_results_equal(results["fixed"], jobs["fixed"](), f"{case} repeat")
        tree_bytes = {}
        for name, visits in counts.items():
            tree_bytes[name], retained = inspect_tree(visits)
            assert_results_equal(results[name], retained, f"{case} {name} retained")
        del retained

    samples = {name: [] for name in counts}
    for i in range(repeat):
        for name in reversed(jobs) if i % 2 else jobs:
            start = time.perf_counter()
            jobs[name]()
            samples[name].append(time.perf_counter() - start)
    if native:
        print(case, "retained tree bytes per run")
    else:
        print(case, f"temporary bytes fixed={static_bytes}, variable={row_bytes}")
    for name, times in samples.items():
        visits = int(np.sum(np.asarray(results[name].visits), dtype=np.int64))
        extra = f", {tree_bytes[name]} retained tree bytes" if native else ""
        print(
            f"{name} {visits} visits, {1000 * statistics.median(times):.3f} ms{extra}",
            flush=True,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=int, default=128)
    cli.add_argument("--repeat", type=int, default=7)
    cli.add_argument(
        "--native-only",
        action="store_true",
        help="benchmark arbolearn_native on CPU without importing JAX",
    )
    cli.add_argument(
        "--workers",
        type=int,
        metavar="N",
        help="CPU worker threads for --native-only (default: 1)",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--paired", action="store_true")
    cli.add_argument(
        "--diagnose",
        action="store_true",
        help="with --paired, check decisions and report numeric drift without timing",
    )
    mode.add_argument(
        "--row-budgets",
        action="store_true",
        help="compare a fixed budget with variable per-row budgets",
    )
    args = cli.parse_args()
    if args.paired and args.native_only:
        cli.error("--paired cannot be combined with --native-only")
    if args.diagnose and not args.paired:
        cli.error("--diagnose requires --paired")
    if args.workers is not None and not args.native_only:
        cli.error("--workers requires --native-only")
    workers = 1 if args.workers is None else args.workers
    if min(args.batch, args.repeat, workers) <= 0:
        cli.error("batch, repeat and workers must be positive")
    if args.native_only:
        label = "worker" if workers == 1 else "workers"
        print(f"arbolearn_native CPU, {workers} {label}, {args.batch} trees")
        if args.row_budgets:
            for case in (CASES[0], CASES[1], CASES[3], CASES[-1]):
                measure_rows(
                    case, args.batch, args.repeat, native=True, workers=workers
                )
        else:
            for case in CASES:
                measure_native(case, args.batch, args.repeat, workers)
        return

    import arbolearn_jax
    import jax

    modules = [arbolearn_jax]
    if args.paired:
        import original_jax

        modules.insert(0, original_jax)
    print(f"{jax.devices()[0].device_kind}, JAX {jax.__version__}, {args.batch} trees")
    if args.row_budgets:
        for case in (CASES[0], CASES[1], CASES[3], CASES[-1]):
            measure_rows(case, args.batch, args.repeat)
    else:
        for case in CASES:
            measure(case, args.batch, args.repeat, modules, diagnostic=args.diagnose)


if __name__ == "__main__":
    main()
