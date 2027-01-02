"""Verify the recorded decisions and compute the paired scheduling contrasts."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import fsum, isfinite
from statistics import mean, median

import panels as p
from panels import reference as ref
from panels import require

SCOPES = ("full", "finish")
FORMAT = {
    "paired": "w model b n scope method ref median_a median_b ord15_a ord15_b median lo hi changed vs_g cpu_flips worst max_error contrast_pass full_vs_g_pass",
    "clocks": "w model b n scope method batch_ns roots_s model_rows launches read_bytes resident_bytes shared_bytes used_bytes equal_actions equal_ns",
    "decisions": "w model b n method count return_ticks regret hits loss4 cpu_flips worst_flip g_flips worst_g err_v err_node err_root max_mass",
    "shape": "key nodes unique levels covered best_covered missed_ticks within_ticks init_ns",
    "load": "w model n method batches process_ns sustained_ns roots_s samples settled before_pct before_MiB peak_MiB busy_pct watts MHz max_ms",
}


def contrasts(w):
    direct = [(method, "g") for method in p.methods(w) if method != "g"]
    return [*direct, ("a", "s"), *([("w", "s")] if w == 32 else [])]


def payload(w, b, n, kind):
    slots = (b + 1) * n
    if kind == "net":
        return 7620512 + 48 * slots + 284 * n
    states = 14113 if w == 4 else 8193
    return states * (16 * w + 12) + 36 * slots + n * (12 + 8 * (w + 2))


@dataclass(frozen=True)
class Root:
    state: int
    key: int
    q: list
    action: int
    visits: list
    policy: list
    value: float


def root(fields, lane, w, b):
    pos, state, key, q, a, counts, policy, value = fields
    state, key, a = map(int, (state, key, a))
    q, counts = map(ref.vector, (q, counts))
    policy = ref.vector(policy, float)
    value = float(value)
    require(
        int(pos) == lane
        and 0 <= state < (2352 if w == 4 else 1024)
        and 0 <= key < 2**32,
        "root index",
    )
    require(
        len(q) == len(counts) == len(policy) == w
        and min(counts) >= 0
        and sum(counts) == b,
        "root width or budget",
    )
    require(
        isfinite(value)
        and all(
            isfinite(v) and v >= 0 and (v > 0) == (m > 0)
            for v, m in zip(policy, counts, strict=True)
        )
        and abs(fsum(policy) - 1) <= 1e-11,
        "root mass or support",
    )
    require(a == policy.index(max(policy)), "host action")
    return Root(state, key, q, a, counts, policy, value)


def elapsed(row, params, key, groups):
    w, b, n, _, kind = params
    stream = ref.words(
        key + 0xE834B2EE00000000 + (b << 44) + (n << 32) + ((kind == "net") << 43)
    )
    timed = [(scope, method) for scope in SCOPES for method in p.methods(w)]
    samples = {tag: [] for tag in timed}
    order = list(range(len(timed)))
    for group in range(groups + 1):
        for i in reversed(range(1, len(order))):
            j = ref.index(stream, i + 1)
            order[i], order[j] = order[j], order[i]
        pair = [0] * len(timed)
        for turn, methods in enumerate((order, reversed(order))):
            for j, i in enumerate(methods):
                *labels, ns = map(int, row("clock", 5))
                require(
                    labels == [group, turn, j, i] and ns > 0, "clock order or duration"
                )
                pair[i] += ns
        if group:
            for name, ns in zip(timed, pair, strict=True):
                samples[name].append(ns)
    return samples


class Run:
    def __init__(self, params, row, groups):
        w, b, n, seed, kind = self.params = params
        self.setup = row("setup", 8)
        require(self.setup[:5] == list(map(str, params)), "workload dimensions")
        self.height, self.unique = map(int, self.setup[5:7])
        self.levels = ref.vector(self.setup[-1])
        states = 14113 if w == 4 else 8193
        require(
            len(self.levels) == self.height + 1
            and 1 <= self.height <= b
            and min(self.levels) >= 0
            and self.levels[0] == n
            and sum(self.levels) == n * (b + 1)
            and n <= self.unique <= min(n * (b + 1), states),
            "tree layout",
        )
        self.roots = [root(row("row", 8), lane, w, b) for lane in range(n)]
        starts = ref.starts(seed, states // (6 if w == 4 else 8))
        require(
            all((r.state, r.key) == next(starts) for r in self.roots),
            "root draw or search key",
        )
        self.memory, self.init_ns = map(int, row("layout", 2))
        require(
            self.memory == payload(w, b, n, kind) and self.init_ns > 0,
            "device allocation or setup",
        )
        self.actions = {"cpu": [r.action for r in self.roots]}
        self.errors = {"cpu": (0.0, 0.0, 0.0, 0.0)}
        for method in p.methods(w):
            actual, v, node, out, mass, flips, picks = row("check", 7)
            errors = tuple(map(float, (v, node, out, mass)))
            limits = (1e-6 if kind == "net" else 0.0, 1e-9, 1e-9, 1e-11)
            require(
                actual == method
                and all(0 <= x <= limit for x, limit in zip(errors, limits)),
                "method order or device error",
            )
            actions = ref.vector(picks)
            require(
                len(actions) == n and all(0 <= a < w for a in actions), "device actions"
            )
            changes = [
                (r, a)
                for r, a in zip(self.roots, actions, strict=True)
                if r.action != a
            ]
            require(len(changes) == int(flips), "flip count")
            # A different maximizer requires movement of at least half its original gap.
            require(
                all(
                    errors[2] > 0 and r.policy[r.action] - r.policy[a] <= 2 * errors[2]
                    for r, a in changes
                ),
                "flip outside root error",
            )
            self.actions[method] = actions
            self.errors[method] = errors
        self.pairs = elapsed(row, params, self.roots[0].key, groups)


def decode(raw, cases, groups=16):
    lines = iter(raw.decode("ascii").splitlines())
    runs = {}
    for key, params in cases.items():

        def row(kind, size, cell=key):
            fields = next(lines, "").split()
            require(
                fields[:2] == [kind, cell] and len(fields) == size + 2,
                f"{cell} expected {kind} with {size} fields",
            )
            return fields[2:]

        runs[key] = Run(params, row, groups)
    require(next(lines, None) is None, "trailing record")
    return runs


class Requests:
    """Count reached states in the independent local-value recursion."""

    def __init__(self, game):
        self.game = game
        self.sign = game.sign
        self.w = game.w
        self.seen = set()

    def row(self, state):
        self.seen.add(state)
        return self.game.row(state)


def bound(game, b):
    # Ties raise the sum above the strict-order minimum. The largest weight is fixed even with ties.
    peak, floor = (6, 12) if game.w == 4 else (32, 89)
    denominator = game.w * peak
    for t in range(game.horizon):
        for x, y in game.pairs:
            denominator = min(denominator, sum(game.row((t, x, y))[1]))
            if denominator == floor:
                break
        if denominator == floor:
            break
    size, depth = b + 1, 0
    while size > 1:
        size = ((size - 1) * peak + denominator - 1) // denominator
        depth += 1
    return depth


def replay_batch(game, seed, b, stage):
    # Reuse each prefix across batch sizes and predictors. The network never changes a transition, prior, or allocation.
    requests = Requests(game)
    levels = Counter()
    depth = bound(game, b)
    starts = ref.starts(seed, len(game.pairs))
    for lane in range(max(len(run.roots) for run in stage)):
        i, key = next(starts)
        state = (0, *game.pairs[i])
        result, _, _ = ref.recursive(requests, state, key, b, levels, True)
        for run in stage:
            _, _, n, _, kind = run.params
            if lane >= n:
                continue
            r = run.roots[lane]
            require(
                (r.state, r.key) == (i, key)
                and tuple(r.q) == game.q[i]
                and r.visits == result["counts"],
                "wrong root, integer DP, or credits",
            )
            if kind == "local":
                require(
                    abs(result["value"] - r.value) <= 1e-9
                    and all(
                        abs(x - y) <= 1e-9
                        for x, y in zip(result["policy"], r.policy, strict=True)
                    ),
                    "local CPU replay",
                )
            if lane + 1 == n:
                require(
                    len(requests.seen) == run.unique
                    and max(levels) <= run.height == depth
                    and run.levels == [levels[d] for d in range(depth + 1)],
                    "state or level counts",
                )
    for kind in ("local", "net"):
        subset = [run.roots for run in stage if run.params[4] == kind]
        if subset:
            base = max(subset, key=len)
            require(
                all(rows == base[: len(rows)] for rows in subset),
                "inconsistent root prefix",
            )


def replay(runs):
    tasks = {}
    for run in runs.values():
        w, b, _, seed, _ = run.params
        tasks.setdefault((w, seed), {}).setdefault(b, []).append(run)
    for (w, seed), budgets in tasks.items():
        game = ref.Game(w, seed)
        for b, group in budgets.items():
            replay_batch(game, seed, b, group)


def gate(x, y):
    require(len(x) == len(y) == 16 and min(x + y) > 0, "expected 32 positive ratios")
    combined = sorted(x + y)
    return (
        median(x),
        median(y),
        sorted(x)[14],
        sorted(y)[14],
        median(combined),
        combined[6],
        combined[25],
    )


def primary(pair, scope, method, reference):
    ratios = [
        [
            Fraction(x, y)
            for x, y in zip(
                r.pairs[scope, method], r.pairs[scope, reference], strict=True
            )
        ]
        for r in pair
    ]
    a, b, order_a, order_b, center, lo, hi = gate(*ratios)
    changed = base = cpu = worst = 0
    methods = {method, reference, "g"}
    for r in pair:
        for j, root in enumerate(r.roots):
            action = r.actions[method][j]
            other = r.actions[reference][j]
            changed += action != other
            base += any(r.actions[k][j] != r.actions["g"][j] for k in methods)
            cpu += any(r.actions[k][j] != root.action for k in methods)
            worst = max(worst, root.q[other] - root.q[action])
    error = max(max(r.errors[k][:3]) for r in pair for k in methods)
    # Require 15 strict successes within each panel. Never pool a weak panel with a stronger one to qualify the contrast.
    passed = max(order_a, order_b) < Fraction(19, 20) and changed == base == cpu == 0
    direct = scope == "full" and reference == "g"
    return (
        scope,
        method,
        reference,
        *map(float, (a, b, order_a, order_b, center, lo, hi)),
        changed,
        base,
        cpu,
        worst,
        error,
        int(passed),
        int(passed) if direct else "NA",
    )


def decisions(pair, method):
    gains = []
    losses = []
    changed = []
    original = []
    for run in pair:
        for r, a, g in zip(
            run.roots, run.actions[method], run.actions["g"], strict=True
        ):
            gains.append(r.q[a])
            losses.append(max(r.q) - r.q[a])
            if a != r.action:
                changed.append(r.q[r.action] - r.q[a])
            if a != g:
                original.append(r.q[g] - r.q[a])
    error = map(max, zip(*(run.errors[method] for run in pair), strict=True))
    return (
        method,
        len(gains),
        mean(gains),
        mean(losses),
        losses.count(0),
        sum(x >= 4 for x in losses),
        len(changed),
        max([0, *changed]),
        len(original),
        max([0, *original]),
        *error,
    )


def clocks(pair, scope, method):
    w, b, n, _, kind = pair[0].params
    ns = median([value for r in pair for value in r.pairs[scope, method]]) / 2
    network = kind == "net" and scope == "full"
    calls = 1 + int(scope == "full") + int(network)
    predictions = mean(r.unique for r in pair) if network else 0
    shared = 0 if method == "g" else 16 * (b + 1) + 8 * (w + 1)
    same = all(r.actions[method] == r.actions["g"] == r.actions["cpu"] for r in pair)
    return (
        scope,
        method,
        ns,
        n * 1e9 / ns,
        predictions,
        calls,
        4 * n,
        pair[0].memory,
        shared,
        shared - 4 * (b + 1) if method in ("s", "a") else shared,
        int(same),
        ns if same else "NA",
    )


def shape(key, r):
    covered = []
    missed = []
    within = []
    for root in r.roots:
        visited = [v for v, k in zip(root.q, root.visits, strict=True) if k]
        best = max(visited)
        covered.append(len(visited))
        missed.append(max(root.q) - best)
        within.append(best - root.q[root.action])
    return (
        key,
        sum(r.levels),
        r.unique,
        ",".join(map(str, r.levels)),
        mean(covered),
        missed.count(0),
        mean(missed),
        mean(within),
        r.init_ns,
    )


def telemetry(record, key, method, run):
    w, _, n, _, kind = run.params
    setup, first, last = record["result"].splitlines()
    require(setup.split() == ["setup", key, *run.setup], "profile inputs")
    tag, name, mode, actions = first.split()
    require(
        (tag, name, mode) == ("profile", key, method)
        and ref.vector(actions) == run.actions[method],
        "profile actions",
    )
    tag, name, mode, *fields = last.split()
    batches, start, stop, ns = map(int, fields)
    require(
        (tag, name, mode) == ("load", key, method)
        and batches > 0
        and 2_600_000_000 <= ns < record["wall_ns"]
        and abs(stop - start - ns) < 5_000_000,
        "profile duration",
    )
    before, active, steady = p.sensors.checked_samples(record, start, stop)
    gaps = [(y[0] - x[0]) / 1e6 for x, y in pairwise(active)]
    require(50 <= median(gaps) <= 180 and min(gaps) > 1, "buffered sensor samples")
    return (
        w,
        kind,
        n,
        method,
        batches,
        record["wall_ns"],
        ns,
        batches * n * 1e9 / ns,
        len(active),
        len(steady),
        before[1],
        before[2],
        max(row[2] for row in active),
        *(mean(row[j] for row in steady) for j in (1, 3, 4)),
        max(gaps),
    )


def table(name, rows):
    columns = FORMAT[name].split()
    lines = ["\t".join(columns)]
    for row in rows:
        require(len(row) == len(columns), f"{name} columns")
        lines.append(
            "\t".join(
                format(x, ".10g") if isinstance(x, float) else str(x) for x in row
            )
        )
    return ("\n".join(lines) + "\n").encode("ascii")


def summarize(runs, profiles, keys):
    rows = {k: [] for k in FORMAT}
    for w, kind in p.TASKS:
        for b in p.BUDGETS:
            for n in p.SIZES:
                group = (w, kind, b, n)
                names = [p.name(panel, w, b, n, kind) for panel in p.PANELS]
                pair = [runs[key] for key in names]
                for key in names:
                    rows["shape"].append(shape(key, runs[key]))
                for method in ("cpu", *p.methods(w)):
                    rows["decisions"].append((*group, *decisions(pair, method)))
                for scope in SCOPES:
                    for method in p.methods(w):
                        rows["clocks"].append((*group, *clocks(pair, scope, method)))
                    for candidate, ref_name in contrasts(w):
                        rows["paired"].append(
                            (*group, *primary(pair, scope, candidate, ref_name))
                        )
    rows["load"] = sorted(
        telemetry(record, key, method, runs[key])
        for (key, method), record in zip(p.profiles(keys), profiles, strict=True)
    )
    return {f"{k}.tsv": table(k, data) for k, data in rows.items()}
