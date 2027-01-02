"""Locate a precision-dependent decision in the take-away search.

Use PYTHONPATH=research/jax:examples/accelerator. Evaluate every prefix of the binary take-away search. A third, passive utility records a binary path code. Neither player ever reads this coordinate. Check against a normal two-player run.

Use --native-only to run independent Rust f32 (via Table.to_f32()) and f64 searches without loading JAX. This needs NumPy, arbolearn_native and examples/accelerator on the path. It compares those two independent searches, then runs the NumPy tie replay on the f64 paths (the replay is not a search). With --compare-native, check all six fields and paths of JAX f64 against Rust f64, and report the first JAX f32 vs Rust f32 mismatch if any. Pass --isolate-division with --compare-native to repeat JAX searches with a temporarily widened quotient. On a shared GPU set XLA_PYTHON_CLIENT_PREALLOCATE=false.
"""

import argparse
from fractions import Fraction
from functools import partial

import numpy as np
import take_away


def tagged(stones, player, path, *, double):
    import jax.numpy as jnp

    plain = take_away.predict(stones, player, double=double)
    code = path[:, None].astype(plain.value.dtype)
    return plain._replace(
        state=(stones, player, path),
        value=jnp.concatenate((plain.value, code), axis=-1),
    )


def step(params, key, state, action, *, double):
    import jax.numpy as jnp
    from arbolearn_jax import Transition

    del params, key
    stones, player, path = state
    node = tagged(stones - action - 1, 1 - player, 2 * path + action, double=double)
    return Transition(node, jnp.zeros_like(node.value), jnp.ones_like(node.value[:, 0]))


def match(plain, other, atol):
    """Check all six fields, ignoring a passive third player. Return the largest gap."""
    largest = 0.0
    for name in plain._fields:
        a = np.asarray(getattr(plain, name))
        b = np.asarray(getattr(other, name))
        if name in {"value", "qvalues", "policy_value"}:
            b = b[..., :2]
        if name in {"action", "visits"}:
            np.testing.assert_array_equal(a, b, err_msg=name)
        else:
            np.testing.assert_allclose(a, b, rtol=0, atol=atol, err_msg=name)
            largest = max(largest, float(np.abs(a - b).max()))
    return largest


def prefixes(budget, double):
    import jax
    import jax.numpy as jnp
    from arbolearn_jax import search

    counts = jnp.arange(budget + 1, dtype=jnp.int32)
    stones = jnp.repeat(jnp.arange(8, 16, dtype=jnp.int32), budget + 1)
    player = jnp.zeros_like(stones)

    def run(root, model):
        return jax.device_get(
            search(
                root,
                None,
                jax.random.key(0),
                partial(model, double=double),
                budget=budget,
                row_budgets=jnp.tile(counts, 8),
            )
        )

    result = run(tagged(stones, player, jnp.ones_like(stones), double=double), step)
    plain = run(take_away.predict(stones, player, double=double), take_away.play)
    match(plain, result, 1e-6)
    return plain, decode(result.value, plain.visits, 0.2)


def decode(value, visits, atol):
    """Recover each visit's path and payoff from tagged root means at all budgets."""
    values = np.asarray(value, dtype=np.float64).reshape(8, -1, 3)
    visits = np.asarray(visits).reshape(8, -1, 2)
    # The root mean includes the root evaluation, whose path code is one.
    total = values * (1 + np.arange(values.shape[1]))[None, :, None]
    difference = np.diff(total, axis=1)
    integers = np.rint(difference)
    np.testing.assert_allclose(difference, integers, rtol=0, atol=atol)
    codes = integers[:, :, 2].astype(int)
    paths = []
    for stones, row in enumerate(codes, 8):
        decoded = []
        for i, code in enumerate(row):
            if code < 2:
                raise ValueError("not a path code")
            path = tuple(int(x) for x in bin(code)[3:])
            left = stones - len(path) - sum(path)
            if left < 0 or not path:
                raise ValueError("not a valid trajectory")
            value = 0 if left else (1 if len(path) % 2 else -1)
            if value != integers[stones - 8, i, 0]:
                raise ValueError("payoff disagrees with path code")
            decoded.append((path, value))
        # With two actions a partial last round chooses the current leader.
        # Check that all preceding visit counts really are prefixes.
        counts = np.eye(2, dtype=int)[[p[0] for p, _ in decoded]]
        np.testing.assert_array_equal(counts.cumsum(0), visits[stones - 8, 1:])
        paths.append(decoded)
    return paths


def unrolled():
    """Give every path its own table row, tagged by its code. Rows 0..7 are the roots."""
    rules = list(take_away.states())
    nodes = [(2 * stones, 1) for stones in range(8, 16)]
    rows = []
    for state, code in nodes:  # The list grows until every path ends.
        rule = rules[state]
        child = [0, 0]
        for action, legal in enumerate(rule["legal"]):
            if legal:
                child[action] = len(nodes)
                nodes.append((rule["child"][action], 2 * code + action))
        value = [*rule["value"], code]
        rows.append({**rule, "value": value, "child": child, "reward": [[0.0] * 3] * 2})
    return rows


def native_prefixes(budget, workers, cuda, *, double=True, compensated=False):
    from arbolearn_native import Table

    where = f"CPU, worker limit {workers}" if cuda is None else f"CUDA device {cuda}"
    kind = "f64" if double else "f32"
    print(f"Rust {kind}, plain and tagged tables both on {where}")

    def run(rows, roots):
        table = Table(rows, workers=workers, cuda=cuda)
        if not double:
            table = table.to_f32(compensated=compensated)
        return table.search(
            [root for root in roots for _ in range(budget + 1)],
            budget=budget,
            row_budgets=[*range(budget + 1)] * 8,
            arrays=True,
        )

    plain = run(list(take_away.states()), range(16, 32, 2))
    result = run(unrolled(), range(8))
    gap = match(plain, result, 1e-12 if double else 1e-6)
    print(
        f"{8 * (budget + 1)} roots, all six fields match the plain table, largest gap {gap:.3g}"
    )
    return plain, decode(result.value, plain.visits, 1e-6 if double else 0.2)


def advance(q, reward, n):
    """Update a running mean in the precision of q."""
    dtype = type(q)
    return q + (dtype(reward) - q) / dtype(n)


class Means:
    """Keep exact sums and update both running means in the acting player's frame."""

    def __init__(self):
        self.counts = [0, 0]
        self.sums = [0, 0]
        self.means = [[dtype(0)] * 2 for dtype in (np.float32, np.float64)]

    def add(self, action, value):
        self.counts[action] += 1
        self.sums[action] += value
        for q in self.means:
            q[action] = advance(q[action], value, self.counts[action])

    def read(self):
        exact = [
            Fraction(s, n) if n else None
            for s, n in zip(self.sums, self.counts, strict=True)
        ]
        return tuple(self.counts), exact, [tuple(q) for q in self.means]


def replay(decoded):
    """Reconstruct the root and every visited parent in chronological order."""
    root = Means()
    parents = {(): root}
    for path, payoff in decoded:
        for depth, action in enumerate(path):
            prefix = path[:depth]
            if prefix not in parents:
                parents[prefix] = Means()
            parents[prefix].add(action, payoff if depth % 2 == 0 else -payoff)
        yield root.read(), parents


def check_tie(stones, visit, parent, state, counts):
    actual, exact, means = state
    print(
        f"{stones} stones before visit {visit}, parent {parent}, "
        f"counts {actual}, exact Q {list(map(str, exact))}"
    )
    for name, (a, b) in zip(("f32", "f64"), means, strict=True):
        print(f"  {name} replay Q {[f'{q:.12g}' for q in (a, b)]}, gap {b - a:.12g}")
    if actual != counts or exact != [0, 0]:
        raise ValueError("unexpected exact means or visit counts")
    if means[0][1] <= means[0][0] or means[1][1] != means[1][0]:
        raise ValueError("expected rounding to break only the f32 tie")


def ties(plain, paths):
    """Measure what rounding leaves behind where the two root actions tie exactly."""
    print("NumPy replay of root Q on the f64 paths above, not an f32 search")
    qvalues = plain.qvalues.reshape(8, -1, 2, 2)
    drift = 0.0
    examples = {(10, 115): ((0,), (23, 33)), (11, 114): ((), (57, 57))}
    for stones, decoded in enumerate(paths, 8):
        tied = []
        for n, (state, parents) in enumerate(replay(decoded), 1):
            counts, exact, means = state
            for action in (0, 1):
                if counts[action]:
                    q = qvalues[stones - 8, n, action, 0]
                    drift = max(drift, abs(float(means[1][action] - q)))
            if (stones, n) in examples:
                prefix, expected = examples.pop((stones, n))
                if decoded[n][0][: len(prefix)] != prefix:
                    raise ValueError("the next visit missed the expected parent")
                check_tie(stones, n + 1, prefix, parents[prefix].read(), expected)
            if None not in exact and exact[0] == exact[1]:
                tied.append((n, exact[0], means))
        print(f"{stones} stones, {len(tied)} exact ties")
        for k, name in enumerate(("f32", "f64")):
            # Subtract as fractions so the measurement adds no rounding.
            rows = [(n, q, [Fraction(float(x)) for x in m[k]]) for n, q, m in tied]
            gaps = [(abs(b - a), n) for n, _, (a, b) in rows if a != b]
            error = max((abs(x - q) for _, q, pair in rows for x in pair), default=0)
            worst, at = max(gaps, default=(0, None))
            print(
                f"  {name} nonzero gap at {len(gaps)}, largest {float(worst):.6g}"
                f"{f' after {at} visits' if gaps else ''}, "
                f"largest Q error {float(error):.6g}, visits {[n for _, n in gaps]}"
            )
    print(f"Largest gap between the f64 replay and Rust root Q {drift:.3g}")
    if drift > 1e-12:
        raise ValueError("the f64 replay disagrees with the Rust root Q")
    if examples:
        raise ValueError("missing precision cases")


def explain(stones, i, prior, a, b):
    length = next(
        (j for j, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
        min(len(a), len(b)),
    )
    shared = a[:length]
    parent = Means()
    for path, value in prior:
        if len(path) > length and path[:length] == shared:
            parent.add(path[length], (-1) ** length * value)
    counts, exact, means = parent.read()

    def online(pair):
        return [
            f"{v:.12g}" if n else "unvisited" for n, v in zip(counts, pair, strict=True)
        ]

    print(
        f"{stones} stones, first split at visit {i + 1}, parent {shared}, "
        f"f32 chose {a[length] if length < len(a) else 'stop'}, "
        f"f64 chose {b[length] if length < len(b) else 'stop'}, "
        f"counts {list(counts)}, exact Q {list(map(str, exact))}, "
        f"f32 replay {online(means[0])}, "
        f"f64 replay {online(means[1])}"
    )


def compare(budget, single, a, double, b):
    different = np.count_nonzero(single.action != double.action)
    visits = np.count_nonzero((single.visits != double.visits).any(-1))
    print(
        f"{8 * (budget + 1)} roots, different recommendations {different}, different visit rows {visits}"
    )
    for stones, (x, y) in enumerate(zip(a, b, strict=True), 8):
        for i, ((left, _), (right, _)) in enumerate(zip(x, y, strict=True)):
            if left != right:
                explain(stones, i, x[:i], left, right)
                break
    last = np.arange(budget, 8 * (budget + 1), budget + 1)
    for row in last:
        gap = abs(single.value[row, 0] - double.value[row, 0])
        if gap > 1e-5:
            print(
                f"{8 + row // (budget + 1)} stones at {budget}, value gap {gap:.9g}, cumulative gap {gap * (budget + 1):.6g}"
            )


def first_mismatch(expected, actual, atol):
    """Return the first field mismatch using match's field and tolerance rules."""
    largest = 0.0
    for name in expected._fields:
        a = np.asarray(getattr(expected, name))
        b = np.asarray(getattr(actual, name))
        if name in {"value", "qvalues", "policy_value"}:
            b = b[..., :2]
        if name in {"action", "visits"}:
            bad = np.argwhere(a != b)
            if bad.size:
                idx = tuple(int(x) for x in bad[0])
                return f"{name}{idx}: JAX {a[idx]} vs Rust {b[idx]}", largest
        else:
            diff = np.abs(a - b)
            largest = max(largest, float(diff.max()))
            bad = np.argwhere(~np.isclose(a, b, rtol=0, atol=atol, equal_nan=True))
            if bad.size:
                idx = tuple(int(x) for x in bad[0])
                return (
                    (
                        f"{name}{idx}: JAX {a[idx]:.9g} vs Rust {b[idx]:.9g} "
                        f"(gap {diff[idx]:.3g} > {atol:g})"
                    ),
                    largest,
                )
    return None, largest


def first_path_mismatch(expected, actual):
    """Return the first visit where two decoded path lists diverge."""
    for stones, (x, y) in enumerate(zip(expected, actual, strict=True), 8):
        for i, ((left, _), (right, _)) in enumerate(zip(x, y, strict=True)):
            if left != right:
                return stones, i, left, right
    return None


def run(budget):
    single, a = prefixes(budget, False)
    double, b = prefixes(budget, True)
    compare(budget, single, a, double, b)
    return single, a, double, b


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cuda", type=int)
    route = cli.add_mutually_exclusive_group()
    route.add_argument(
        "--native-only",
        action="store_true",
        help="run independent Rust f32 and f64 searches without loading JAX",
    )
    route.add_argument(
        "--compare-native",
        action="store_true",
        help="check JAX f64 against Rust f64 and report the first JAX f32 vs Rust f32 mismatch",
    )
    cli.add_argument(
        "--isolate-division",
        action="store_true",
        help="with --compare-native, repeat JAX f32 with only the backup quotient computed in f64",
    )
    cli.add_argument("--workers", type=int, help="Rust CPU worker limit (default 1)")
    args = cli.parse_args()
    if args.isolate_division and not args.compare_native:
        cli.error("--isolate-division requires --compare-native")
    native = args.native_only or args.compare_native
    if args.workers is not None:
        if not native or args.cuda is not None:
            cli.error("--workers requires Rust CPU search")
        if args.workers < 1:
            cli.error("expected a positive worker limit")
    if native and args.cuda is not None:
        from arbolearn_native import cuda_count

        if not 0 <= args.cuda < cuda_count():
            cli.error("native GPU search requires a CUDA build and a visible GPU")
    workers = args.workers or 1
    if args.native_only:
        single, single_paths = native_prefixes(128, workers, args.cuda, double=False)
        double, paths = native_prefixes(128, workers, args.cuda, double=True)
        print("Independent Rust f32 and f64 searches")
        compare(128, single, single_paths, double, paths)
        fixed, fixed_paths = native_prefixes(
            128, workers, args.cuda, double=False, compensated=True
        )
        print("Rust f32 with compensated backups versus f64")
        compare(128, fixed, fixed_paths, double, paths)
        ties(double, paths)
        return

    import jax

    jax.config.update("jax_enable_x64", True)
    device = jax.devices("cpu" if args.cuda is None else "gpu")[args.cuda or 0]
    print(f"JAX {jax.__version__} on {device.device_kind}")
    with jax.default_device(device):
        single, single_paths, double, paths = run(128)
    if args.compare_native:
        plain, actual = native_prefixes(128, workers, args.cuda, double=True)
        gap = match(double, plain, 1e-12)
        print(f"JAX f64 and Rust f64 agree on all six fields, largest gap {gap:.3g}")
        if paths != actual:
            raise ValueError("JAX f64 and Rust f64 visited different paths")
        print("Identical f64 paths at every visit")

        single_plain, single_actual = native_prefixes(
            128, workers, args.cuda, double=False
        )
        if args.isolate_division:
            from _division import experiment

            with jax.default_device(device):
                experiment(
                    128,
                    prefixes,
                    first_path_mismatch,
                    first_mismatch,
                    (single, single_paths),
                    (single_plain, single_actual),
                )
        mismatch, single_gap = first_mismatch(single, single_plain, 1e-6)
        if mismatch is None:
            print(
                f"JAX f32 and Rust f32 agree on all six fields, largest gap {single_gap:.3g}"
            )
        else:
            print(f"First JAX f32 vs Rust f32 field mismatch: {mismatch}")
        path_mismatch = first_path_mismatch(single_paths, single_actual)
        if path_mismatch is None:
            print("Identical f32 paths at every visit")
        else:
            stones, i, left, right = path_mismatch
            print(
                f"First JAX f32 vs Rust f32 path mismatch: {stones} stones, "
                f"visit {i + 1}, JAX {left}, Rust {right}"
            )


if __name__ == "__main__":
    main()
