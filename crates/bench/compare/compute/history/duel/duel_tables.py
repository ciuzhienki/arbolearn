"""Select one recipe per architecture and decide whether to open the screen."""

import collections
import math
import statistics as st

from check_duel import dates, inspect
from duel_design import COPIES, EPS, HEADS, RATES, STOPS, TASKS, N, environment, require


def table(header, rows):
    def field(x):
        if x is None:
            return "-"
        return f"{x:.10f}" if isinstance(x, float) else str(x)

    return (
        "\t".join(header.split())
        + "\n"
        + "".join("\t".join(map(field, row)) + "\n" for row in rows)
    )


def recipe(idx, readout):
    s = idx % 4
    return f"{HEADS[idx // 4]}-{RATES[s]:.3f}-{COPIES[s]}-{readout}"


def estimate(values, multiple=1):
    mean = st.fmean(values)
    error = st.stdev(values) / math.sqrt(len(values))
    radius = st.NormalDist().inv_cdf(1 - 0.025 / multiple) * error
    return mean, error, mean - radius, mean + radius


def contrasts(winners):
    q, b, d = winners

    def at(head, proposal):
        i, r = proposal
        return head * 4 + i % 4, r

    return (
        ("D-Q", d, q),
        ("D-B", d, b),
        ("D-Q@Q", at(2, q), q),
        ("D-Q@D", d, at(0, d)),
        ("D-B@D", d, at(1, d)),
        ("D-Q-step", (9, "L"), (0, "L")),
        ("D-B-step", (9, "L"), (4, "L")),
    )


def difference(x, y):
    return 0.0 if abs(x - y) <= EPS else x - y


def paired(results, left, right, kind):
    changes = []
    for obs in results:
        row = []
        for step in STOPS:
            a = obs[(*left, step, kind)]
            b = obs[(*right, step, kind)]
            row.append((a[0] - b[0], difference(a[1], b[1])))
        changes.append(row)
    raw = [(a[0] + b[0]) / 2 for a, b in changes]
    early = [a[1] for a, _ in changes]
    late = [b[1] for _, b in changes]
    scores = [(a[1] + b[1]) / 2 for a, b in changes]
    return {
        "raw": st.fmean(raw),
        "early": st.fmean(early),
        "late": st.fmean(late),
        "scores": scores,
        "worst": min(early + late),
        "worst_raw": min(z[0] for ab in changes for z in ab),
        "severe": sum(min(a[1], b[1]) <= -0.10 for a, b in changes),
        "gain": sum(max(a[1], b[1]) >= 0.10 for a, b in changes),
    }


def gate(cells):
    c, p = [cells[task, "D-Q"] for task in TASKS]
    mean, se, *_ = estimate(c["scores"])
    return {
        "gain": mean > max(0.01, se),
        "stops": min(c["early"], c["late"]) > 0,
        "matched": st.fmean(cells["Courier", "D-Q@Q"]["scores"]) > 0,
        "additive": st.fmean(cells["Courier", "D-B"]["scores"]) > -0.005,
        "pairs": st.fmean(p["scores"]) > -0.01,
        "safety": all(
            cells[t, k]["severe"] <= 1 for t in TASKS for k in ("D-Q", "D-B")
        ),
    }


class Report:
    def __init__(self):
        self.tasks = {t: [] for t in TASKS}
        self.times = collections.defaultdict(list)
        self.audit = []

    def add(self, task, req, out, clock):
        results, accuracy = inspect(req, out, clock)
        self.tasks[task].append(results)
        self.audit.append(accuracy)
        for a in clock["arms"]:
            for step, t in zip(STOPS, a["windows"], strict=True):
                self.times[a["id"], step].append(
                    (
                        a["setup"],
                        t["fit"],
                        t["fold"],
                        t["average"],
                        t["audit"],
                        *t["build"],
                        *t["inference"],
                    )
                )

    def select(self):
        winners = []
        rows = []
        for h in range(3):
            values = {}
            for idx in range(h * 4, h * 4 + 4):
                for read in ("L", "U"):
                    values[idx, read] = st.fmean(
                        obs[idx, read, k, "seen"][1]
                        for t in TASKS
                        for obs in self.tasks[t]
                        for k in STOPS
                    )
            best = max(values.values())
            pick = next(i for i, v in values.items() if v >= best - EPS)
            winners.append(pick)
            rows.extend((recipe(*i), v, int(i == pick)) for i, v in values.items())
        return winners, rows

    def policy_rows(self):
        for t, results in self.tasks.items():
            for kind in ("seen", "new"):
                model = environment(t, kind)
                for step in STOPS:
                    for idx in range(12):
                        for read in ("L", "U"):
                            vals = [o[idx, read, step, kind] for o in results]
                            payoff, score, mean, adv, sparse = zip(*vals, strict=True)
                            yield (
                                t,
                                kind,
                                step,
                                recipe(idx, read),
                                len(vals),
                                model.random,
                                model.top,
                                *estimate(payoff),
                                min(payoff),
                                st.fmean(score),
                                st.fmean(mean),
                                st.fmean(adv),
                                st.fmean(sparse) if kind == "seen" else None,
                            )

    def tables(self):
        require(all(len(v) == N for v in self.tasks.values()), "history count")
        winners, selection = self.select()
        pairs = []
        cells = {}
        for task, results in self.tasks.items():
            for kind in ("seen", "new"):
                for i, (name, left, right) in enumerate(contrasts(winners)):
                    p = paired(results, left, right, kind)
                    if kind == "new":
                        cells[task, name] = p
                    effect = estimate(p["scores"], 10)
                    pairs.append(
                        (
                            task,
                            kind,
                            name,
                            recipe(*left),
                            recipe(*right),
                            len(results),
                            p["raw"],
                            p["early"],
                            p["late"],
                            *effect[:2],
                            *(effect[2:] if i < 5 else (None, None)),
                            p["worst"],
                            p["worst_raw"],
                            p["severe"],
                            p["gain"],
                        )
                    )
        filters = gate(cells)
        summary = (
            *[recipe(*x) for x in winners],
            *(int(v) for v in filters.values()),
            int(all(filters.values())),
        )
        costs = []
        traffic = []
        for (idx, k), times in sorted(self.times.items()):
            require(len(times) == 2 * N, "clock count")
            name = recipe(idx, "L")[:-2]
            costs.append(
                (name, k, len(times), *(st.median(x) for x in zip(*times, strict=True)))
            )
            ns = sum(j <= k for j in set(dates(120) + dates(288)))
            traffic.append(
                (
                    name,
                    k,
                    392 if idx < 4 else 425,
                    392,
                    k // COPIES[idx % 4],
                    k,
                    2 * k,
                    k * 147,
                    196 * k,
                    3 * k if idx >= 4 else 0,
                    33 * 3 * k if idx >= 8 else 0,
                    ns,
                    ns * 392,
                    273,
                )
            )
        counts, peaks, flips = zip(*self.audit, strict=True)
        return {
            "summary.tsv": table(
                "plain additive centered " + " ".join(filters) + " expand", [summary]
            ),
            "selection.tsv": table("recipe seen_score selected", selection),
            "policies.tsv": table(
                "task grid step recipe n random oracle mean se low high worst score mean_mse centered_mse missing_rate",
                self.policy_rows(),
            ),
            "pairs.tsv": table(
                "task grid contrast left right n mean_raw early late mean se low high worst worst_raw loss_either gain_either",
                pairs,
            ),
            "costs.tsv": table(
                "fit step n setup_ns train_ns fold_ns average_ns audit_ns build_last_ns build_mean_ns eval_last_ns eval_mean_ns",
                costs,
            ),
            "traffic.tsv": table(
                "fit step trained deployed copies current_calls successor_calls current_rows successor_rows extra_head_maps centered_rows captures exported_f32 stop_eval_rows",
                traffic,
            ),
            "checks.tsv": table(
                "histories evaluated_rows score_count max_error changed_actions",
                [
                    (
                        len(self.audit),
                        sum(counts),
                        sum(counts) * 8,
                        max(peaks),
                        sum(flips),
                    )
                ],
            ),
        }
