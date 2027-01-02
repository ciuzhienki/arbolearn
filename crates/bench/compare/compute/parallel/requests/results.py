"""Rebuild public games, check every ordered request, and compare paired calls."""

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import pairwise
from statistics import median

import panels as p
from panels import reference as ref
from panels import require


def payload(w, n, scope, method):
    """Named arrays on the request path. Caller input adds another 8n bytes."""
    states, roots = (14113, 2352) if w == 4 else (8193, 1024)
    table = (16 * w + 12) * states
    if method in ("dp", "lazy"):
        if scope == "resident":
            return 4 * (n + roots), 0
        extra = table + 4 * (states + roots) if method == "dp" else 9760
        return 4 * n + extra, 0
    if method == "one":
        return table + 4 * n, 0
    nodes = 36 * (int(method[1:]) + 1) * n
    if method.startswith("c"):
        return table + nodes + (12 + 8 * (w + 1)) * n, 0
    host = 12 * n + (table if scope == "fresh" else 0)
    return host, table + nodes + (12 + 8 * (w + 2)) * n


@dataclass
class Run:
    w: int
    n: int
    seed: int
    setup: dict
    pairs: dict
    actions: list
    quality: dict
    first_call: dict = field(default_factory=dict)


def decode(raw, cases, groups=p.GROUPS, gpu=True):
    require(raw.endswith(b"\n"), "unterminated record")
    lines = iter(raw.decode("ascii").splitlines())

    def read(prefix, columns):
        fields = next(lines, "").split()
        labels = list(map(str, prefix))
        require(
            fields[: len(labels)] == labels and len(fields) == len(labels) + columns,
            f"expected {' '.join(labels)} and {columns} fields",
        )
        return fields[len(labels) :]

    runs = []
    for key, (w, n, seed, word) in cases.items():
        read(("setup", key, w, n, seed, word), 0)
        setup = {}
        for arm in p.arms(w, gpu=gpu):
            ns, host, device = map(int, read(("layout", key, *arm), 3))
            require(ns == 0 if arm[0] == "fresh" else ns > 0, "setup time")
            require((host, device) == payload(w, n, *arm), "array payload")
            setup[arm] = ns
        first_call = {}
        pairs = {arm: [] for arm in setup}
        actions = []
        for group, order in enumerate(p.order(w, word, groups, gpu=gpu)):
            states, keys = read(("request", key, group), 2)
            observed = list(zip(ref.vector(states), ref.vector(keys), strict=True))
            require(observed == p.starts(w, n, seed, group), "root state or search key")
            calls = {}
            for turn, sequence in enumerate((order, reversed(order))):
                for rank, arm in enumerate(sequence):
                    timing, moves = read(("clock", key, group, turn, rank, *arm), 2)
                    ns = int(timing)
                    result = bytes(map(int, moves.split(",")))
                    require(
                        ns > 0 and len(result) == n and max(result) < w,
                        "clock or action",
                    )
                    if not turn:
                        if group == 1:
                            first_call[arm] = ns
                        calls[arm] = result
                        pairs[arm].append(ns)
                    else:
                        require(calls[arm] == result, "inconsistent reverse actions")
                        pairs[arm][-1] += ns
            actions.append(calls)
        runs.append(
            Run(
                w,
                n,
                seed,
                setup,
                pairs,
                actions,
                {arm: Counter() for arm in setup},
                first_call,
            )
        )
    require(next(lines, None) is None, "trailing record")
    return runs


def first(scores):
    return scores.index(max(scores))


def one(game, state):
    # The independent game stores values from the current mover's perspective.
    moves = game.moves(0, *game.pairs[state])
    return first([reward + game.sign * game.row(child)[2] for reward, child in moves])


def differences(left, right):
    return sum(a != b for a, b in zip(left, right, strict=True))


def sample_lanes(seed, group, n, first_key):
    if n == 1:
        return (0,)
    digest = p.workload.derive(
        f"{seed:064x}", f"requests/check/{group}/{n}/{first_key}"
    )
    return (0, 1 + int(digest[:16], 16) % (n - 2), n - 1)


def check_search(game, cache, start, calls, lane):
    state, key = start
    for budget in p.BUDGETS:
        tag = (state, key, budget)
        if tag not in cache:
            pos = (0, *game.pairs[state])
            result, _, _ = ref.recursive(game, pos, key, budget, Counter(), True)
            cache[tag] = result["policy"]
        policy = cache[tag]
        action = calls["fresh", f"c{budget}"][lane]
        require(max(policy) - policy[action] <= 1e-9, "host search sample")


def evaluate(game, run, cache):
    for stats in run.quality.values():
        stats.clear()
    for group, calls in enumerate(run.actions):
        starts = p.starts(run.w, run.n, run.seed, group)
        for lane in sample_lanes(run.seed, group, run.n, starts[0][1]):
            check_search(game, cache, starts[lane], calls, lane)
        q = [game.q[i] for i, _ in starts]
        best = list(map(max, q))
        exact = bytes(map(first, q))
        greedy = bytes(one(game, i) for i, _ in starts)
        for (scope, method), actions in calls.items():
            stats = run.quality[scope, method]
            other = "resident" if scope == "fresh" else "fresh"
            prefix = "" if group else "warm_"
            stats[prefix + "service"] += differences(actions, calls[other, method])
            if method in ("dp", "lazy"):
                require(actions == exact, "incorrect exact action or tie")
            elif method == "one":
                require(actions == greedy, "incorrect greedy action")
            else:
                peer = ("c" if method.startswith("g") else "g") + method[1:]
                if (scope, peer) in calls:
                    stats[prefix + "device"] += differences(actions, calls[scope, peer])
            if group:
                for row, top, choice in zip(q, best, actions, strict=True):
                    loss = top - row[choice]
                    stats["hits"] += loss == 0
                    stats["regret"] += loss
                    stats["loss4"] += loss >= 4
                    stats["worst"] = max(stats["worst"], loss)
                    stats["return"] += row[choice]
                    stats["roots"] += 1


def check_prefixes(stage):
    for short, long in pairwise(sorted(stage, key=lambda r: r.n)):
        for left, right in zip(short.actions, long.actions, strict=True):
            require(
                left.keys() == right.keys()
                and all(
                    actions == right[arm][: short.n] for arm, actions in left.items()
                ),
                "action prefix changed with batch size",
            )


def replay(runs):
    # Each map has three request sizes sharing prefixes. Keep only one game in memory.
    for w, seed in sorted({(r.w, r.seed) for r in runs}):
        stage = [run for run in runs if (run.w, run.seed) == (w, seed)]
        check_prefixes(stage)
        game = ref.Game(w, seed)
        cache = {}
        for run in stage:
            evaluate(game, run, cache)


def contrast(runs, scope, method, control):
    """An exact fraction per map. Exclude warm calls and pair before dividing."""
    values = []
    for r in runs:
        x = r.pairs[scope, method][1:]
        y = r.pairs[scope, control][1:]
        values.append(median(Fraction(a, b) for a, b in zip(x, y, strict=True)))
    return min(values), median(values), max(values)


def valid(runs, budget):
    return all(
        not stats[field]
        for run in runs
        for (_, method), stats in run.quality.items()
        if method in (f"g{budget}", f"c{budget}")
        for field in ("service", "device", "warm_service", "warm_device")
    )


def challenge(runs, scope, method, gpu):
    """Worst map for each paired difference. All three bounds must hold."""

    def gap(run, metric):
        left = run.quality[scope, method]
        right = run.quality[scope, gpu]
        return Fraction(left[metric] - right[metric], p.GROUPS * run.n)

    return (
        contrast(runs, scope, method, gpu)[2],
        max(gap(run, "regret") for run in runs),
        max(gap(run, "loss4") for run in runs),
    )


def screen(runs, scope, budget):
    gpu, cpu = f"g{budget}", f"c{budget}"
    exact = ("dp", "lazy") if runs[0].w == 32 else ("dp",)
    ratios = {method: contrast(runs, scope, method, gpu) for method in exact}
    control = contrast(runs, scope, gpu, cpu)
    other = next(b for b in p.BUDGETS if b != budget)
    checks = {
        method: challenge(runs, scope, method, gpu) for method in ("one", f"c{other}")
    }
    if not valid(runs, budget):
        return ratios, control, checks, (), (), "invalid"
    winners = tuple(method for method, v in ratios.items() if v[2] <= Fraction(4, 5))
    if winners:
        return ratios, control, checks, winners, (), "stop"
    if control[2] <= Fraction(4, 5) and all(
        v[0] >= Fraction(5, 4) for v in ratios.values()
    ):
        # Matching CPU K cannot veto a GPU that already beats it by 20%.
        veto = tuple(
            method
            for method, (cost, regret, loss4) in checks.items()
            if cost <= 1 and regret <= 0 and loss4 <= 0
        )
        return ratios, control, checks, (), veto, "inconclusive" if veto else "continue"
    return ratios, control, checks, (), (), "inconclusive"


def table(header, rows):
    def show(x):
        return format(float(x), ".12g") if isinstance(x, (Fraction, float)) else str(x)

    fields = header.split()
    lines = ["\t".join(fields)]
    for row in rows:
        require(len(row) == len(fields), "summary width")
        lines.append("\t".join(map(show, row)))
    return ("\n".join(lines) + "\n").encode("ascii")


def amortized(batch, arm):
    """Allocate one actual setup over one or ten interleaved timed calls."""
    if arm[0] != "resident":
        return "-", "-"
    return (
        median(run.setup[arm] + run.first_call[arm] for run in batch),
        median(
            Fraction(run.setup[arm] + sum(run.pairs[arm][1:]), 2 * p.GROUPS)
            for run in batch
        ),
    )


def summary_rows(batch, first_gpu):
    w, n = batch[0].w, batch[0].n
    for arm in p.arms(w):
        scope, method = arm
        times = [median(run.pairs[arm][1:]) / 2 for run in batch]
        clocks = median(times)
        setup = median(run.setup[arm] for run in batch)
        cold = (
            first_gpu.setup[arm]
            if batch[0] is first_gpu and arm == ("resident", "g32")
            else "-"
        )
        scores = [run.quality[arm] for run in batch]
        # Counter addition would discard negative and zero returns.
        total = Counter()
        for score in scores:
            total.update(score)
        require(total["roots"] == len(batch) * p.GROUPS * n, "missing action")
        yield (
            w,
            n,
            scope,
            method,
            setup,
            cold,
            median(run.pairs[arm][0] / 2 for run in batch),
            clocks,
            n * 10**9 / clocks,
            8 * n,
            *payload(w, n, *arm),
            total["roots"],
            total["return"],
            total["regret"],
            total["hits"],
            total["loss4"],
            max(score["worst"] for score in scores),
            total["service"],
            total["device"],
            total["warm_service"],
            total["warm_device"],
            *amortized(batch, arm),
        )


def screen_rows(batch):
    w, n = batch[0].w, batch[0].n
    for scope in p.SCOPES:
        screens = {b: screen(batch, scope, b) for b in p.BUDGETS}
        both = set.intersection(
            *(set(winners) for _, _, _, winners, _, _ in screens.values())
        )
        for b, (ratios, control, checks, winners, veto, decision) in screens.items():
            yield (
                w,
                n,
                scope,
                b,
                *ratios["dp"],
                *ratios.get("lazy", ("-",) * 3),
                *control,
                *(value for check in checks.values() for value in check),
                ",".join(veto) or "-",
                decision,
                ",".join(winners) or "-",
                ",".join(sorted(both)) or "-",
            )


def summarize(runs, elapsed):
    billed = sum(
        sum(run.setup.values()) + sum(sum(v) for v in run.pairs.values())
        for run in runs
    )
    require(0 < billed <= elapsed, "total measured time exceeds process time")
    replay(runs)
    summary, screens = [], []
    for w in p.WIDTHS:
        for n in p.SIZES:
            batch = [run for run in runs if (run.w, run.n) == (w, n)]
            require(len(batch) == len(p.PANELS) * p.MAPS, "incomplete map set")
            summary.extend(summary_rows(batch, runs[0]))
            screens.extend(screen_rows(batch))
    return {
        "summary.tsv": table(
            "w n scope method setup_ns first_gpu_setup_ns warm_batch_ns batch_ns roots_s input_bytes "
            "host_bytes gpu_bytes count return_ticks regret_ticks hits loss4 worst_ticks "
            "service_flips device_flips warm_service_flips warm_device_flips "
            "amortized_1_ns amortized_10_ns",
            summary,
        ),
        "screen.tsv": table(
            "w n scope b dp_gpu_min dp_gpu_median dp_gpu_max "
            "lazy_gpu_min lazy_gpu_median lazy_gpu_max gpu_cpu_min gpu_cpu_median "
            "gpu_cpu_max one_gpu_max one_regret_gap_max one_loss4_rate_gap_max "
            "other_cpu_gpu_max other_cpu_regret_gap_max other_cpu_loss4_rate_gap_max "
            "veto decision faster_exact both_budgets",
            screens,
        ),
    }
