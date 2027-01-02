"""Check and pair the fixed-policy simulator and critic comparisons."""

import argparse
import csv
import io
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, stdev

HERE = Path(__file__).resolve().parent
HEADER = [
    "task",
    "seed",
    "tail",
    "critic",
    "train",
    "truth",
    "model_draws",
    "label_steps",
    "train_real",
    "train_sim",
    "train_leaves",
    "deploy_real",
    "deploy_sim",
    "deploy_leaves",
    "ensemble_leaves",
    "n_step",
    "w1",
    "w2",
    "w4",
    "w8",
    "w13",
    "fit_bias",
    "fit_diagonal",
    "fit_cross",
    "one_mse",
    "single_mse",
    "full_mse",
    "ensemble_mse",
    "one_bias",
    "full_bias",
    "ensemble_bias",
    "oracle_mse",
    "oracle_gap",
    "change_squared",
    "model_cross",
    "critic_cross",
]
SETUP = ["model_draws", "label_steps", "train_real", "train_sim", "train_leaves"]
DEPLOY = ["deploy_real", "deploy_sim", "deploy_leaves"]
PARTS = ["change_squared", "model_cross", "critic_cross"]
REFERENCE = ["oracle_mse", "oracle_gap"]
DEPTHS = (1, 2, 4, 8, 13)
INTEGER = {*SETUP, "n_step", "train", "seed"}
DRAWS = {"lake": 176, "cliff": 592, "inventory": 220}
PREFIXES = (32, 512)
GROUPS = {
    "same": (("a", "a"), ("b", "b")),
    "cross": (("a", "b"), ("b", "a")),
    "real": (("real", "a"), ("real", "b")),
}
ARMS = tuple(pair for group in GROUPS.values() for pair in group)
COMPARISONS = (
    ("cross", "same"),
    ("cross", "ensemble"),
    ("cross", "real"),
    *((name, "one") for name in GROUPS),
)


def seeds(task):
    first = 0x6370_6C67_0000 + 256 * list(DRAWS).index(task)
    return range(first, first + 64)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, scale=0.0):
    return abs(a - b) <= 1e-10 * (1 + abs(a) + abs(b) + abs(scale))


def lake_survival():
    # Under the uniform policy the four directions have equal probability,
    # including under slip. Remove holes and the goal after each transition.
    cells = "SFFFFHFHFFFHHFFG"
    state = {0: 1.0}
    live = [1.0]
    for _ in range(12):
        step = defaultdict(float)
        for i, p in state.items():
            y, x = divmod(i, 4)
            for a, b in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                j = a * 4 + b if 0 <= a < 4 and 0 <= b < 4 else i
                if cells[j] in "SF":
                    step[j] += p / 4
        state = step
        live.append(sum(step.values()))
    return [*live, 0.0]


LAKE = lake_survival()


def check_paths(task, real, n, r):
    real_steps, sim_steps = r["train_real"], r["train_sim"]
    require(sim_steps == 0 if real else real_steps == n, "wrong calibration source")
    steps = real_steps + sim_steps
    for count in (steps, r["label_steps"]):
        require(2 * n <= count <= 13 * n, "invalid trajectory length")
    require(n <= r["train_leaves"] <= 4 * n, "invalid calibration reads")
    if task != "lake":
        # Inventory never ends and the shortest cliff solution takes 13 steps.
        require(steps == r["label_steps"] == 13 * n, "early stop")
        require(r["train_leaves"] == 4 * n, "missing calibration depth")


def check_cost(r, active):
    task, tail = r["task"], r["tail"]
    real = tail == "real"
    models = 1 if real or tail == r["critic"] else 2
    require(r["model_draws"] == models * DRAWS[task], "wrong model budget")
    require(close(r["ensemble_leaves"], 2), "first transition must be live")
    check_paths(task, real, r["train"], r)
    observed, simulated, reads = (r[k] for k in DEPLOY)
    require(close(simulated, 0) if real else close(observed, 1), "wrong tail")
    depth = max(active)
    total = observed + simulated
    if task != "lake":
        live = [1.0] * 13 + [0.0]
    elif real:
        live = LAKE
    else:
        require(min(depth, 2) - 1e-10 <= total <= depth + 1e-10, "invalid tail cost")
        require(
            (1 in active) - 1e-10 <= reads <= len(active - {13}) + 1e-10,
            "invalid active reads",
        )
        return
    require(close(total, sum(live[:depth])), "wrong expected deployment cost")
    require(close(reads, sum(live[d] for d in active)), "wrong live leaf count")


def validate(r):
    task, seed, tail, critic, n = (r[k] for k in HEADER[:5])
    require(task in DRAWS and seed in seeds(task), "unregistered task or seed")
    require((tail, critic) in ARMS and n in PREFIXES, "unregistered cell")
    require(r["n_step"] in DEPTHS, "unregistered single depth")
    weights = {d: r[f"w{d}"] for d in DEPTHS}
    require(all(0 <= w <= 1 for w in weights.values()), "invalid weight")
    require(abs(math.fsum(weights.values()) - 1) <= 1e-12, "wrong mixture mass")
    active = {d for d, w in weights.items() if w > 0}
    check_cost(r, active)

    one, full = r["one_mse"], r["full_mse"]
    tol = 1e-10 * (1 + one)
    for key in ("one", "full", "ensemble"):
        mse, bias = r[f"{key}_mse"], r[f"{key}_bias"]
        require(mse >= 0 and bias * bias <= mse + tol, "negative variance")
    require(
        min(r[k] for k in ("single_mse", "oracle_mse", "oracle_gap")) >= 0,
        "negative risk",
    )
    require(
        r["fit_diagonal"] >= -tol and r["fit_diagonal"] + r["fit_cross"] >= -tol,
        "invalid calibration variance",
    )
    shift = r["full_bias"] - r["one_bias"]
    change = r["change_squared"]
    require(shift * shift <= change + tol, "negative change variance")
    require(
        abs(r["model_cross"] + r["critic_cross"])
        <= 2 * math.sqrt(one * max(0, change)) + tol,
        "impossible change correlation",
    )
    require(
        close(full - one, math.fsum(r[k] for k in PARTS), one), "bad risk decomposition"
    )
    require(
        r["oracle_mse"] - r["oracle_gap"] <= min(one, full, r["single_mse"]) + tol,
        "violated reference bound",
    )
    if tail == critic:
        require(close(r["full_bias"], r["one_bias"], one), "matched bias changed")
        require(
            abs(r["model_cross"] + r["critic_cross"]) <= tol, "unmatched cross terms"
        )
        require(
            full >= one - tol and r["oracle_mse"] >= one - tol, "matched risk improved"
        )
    elif tail == "real":
        require(abs(r["model_cross"]) <= tol, "model effect on real paths")
    if r["n_step"] == 1:
        require(close(r["single_mse"], one), "wrong one-step risk")
    if active == {1}:
        require(
            close(full, one) and close(r["full_bias"], r["one_bias"]),
            "wrong one-step fit",
        )
    if active == {r["n_step"]}:
        require(close(full, r["single_mse"]), "inconsistent single-depth fit")


def fixed(rows, fields):
    for field in fields:
        require(len({r[field] for r in rows}) == 1, f"inconsistent {field}")


def check_laws(rows):
    # The frozen prediction law depends on the tail and critic. Reaching a
    # depth depends only on the tail. The last horizon never reads a critic.
    plans, singles, lengths, reads = (defaultdict(list) for _ in range(4))
    for r in rows:
        tail, critic, n = r["tail"], r["critic"], r["n_step"]
        active = tuple(d for d in DEPTHS if r[f"w{d}"] > 0)
        lengths[tail, active[-1]].append(r)
        reads[tail, active].append(r)
        singles[tail, n, critic if n < DEPTHS[-1] else None].append(r)
        plans[tail, critic, tuple(r[f"w{d}"] for d in DEPTHS)].append(r)
    for groups, fields in (
        (lengths, DEPLOY[:2]),
        (reads, ["deploy_leaves"]),
        (singles, ["single_mse"]),
        (plans, ["full_mse", "full_bias", *PARTS]),
    ):
        for group in groups.values():
            fixed(group, fields)


def check_pair(short, long):
    both = [*short.values(), *long.values()]
    check_laws(both)
    fixed(both, ["truth", "ensemble_bias", "ensemble_mse", "ensemble_leaves"])
    for critic in ("a", "b"):
        fixed([r for r in both if r["critic"] == critic], ["one_mse", "one_bias"])
    for part in (short, long):
        fixed(list(part.values()), ["label_steps"])
        for tail in ("real", "a", "b"):
            fixed([part[tail, "a"], part[tail, "b"]], SETUP[2:])
    for arm in ARMS:
        fixed([short[arm], long[arm]], REFERENCE)
        # Additional starts must be feasible trajectories in their own right.
        added = {k: long[arm][k] - short[arm][k] for k in SETUP[1:]}
        check_paths(
            long[arm]["task"], arm[0] == "real", PREFIXES[1] - PREFIXES[0], added
        )
    a, b = (short[i, i] for i in ("a", "b"))
    require(
        close(a["ensemble_bias"], (a["one_bias"] + b["one_bias"]) / 2),
        "bad ensemble bias",
    )
    gain = (a["one_mse"] + b["one_mse"]) / 2 - a["ensemble_mse"]
    floor = ((a["one_bias"] - b["one_bias"]) / 2) ** 2
    radius = sum(
        math.sqrt(max(0, row["one_mse"] - row["one_bias"] ** 2)) for row in (a, b)
    )
    tol = 1e-10 * (1 + a["one_mse"] + b["one_mse"])
    require(
        floor - tol <= gain <= floor + radius * radius / 4 + tol,
        "impossible ensemble risk",
    )


def load(source):
    rows = csv.reader(source, strict=True)
    require(next(rows, None) == HEADER, "wrong coupling header")
    table = defaultdict(dict)
    for line, cells in enumerate(rows, 2):
        try:
            r = dict(zip(HEADER, cells, strict=True))
            for k, v in r.items():
                if k in INTEGER:
                    require(v.isascii() and v.isdecimal(), f"invalid count {k}")
                    r[k] = int(v)
                elif k not in ("task", "tail", "critic"):
                    r[k] = float(v)
                    require(math.isfinite(r[k]), f"nonfinite {k}")
            validate(r)
            cell = table[r["task"], r["seed"], r["train"]]
            arm = r["tail"], r["critic"]
            require(arm not in cell, "duplicate orientation")
            cell[arm] = r
        except ValueError as err:
            raise ValueError(f"row {line} ({err})") from err
    for task in DRAWS:
        for seed in seeds(task):
            parts = [table[task, seed, n] for n in PREFIXES]
            require(
                all(len(c) == len(ARMS) for c in parts), f"incomplete {task} {seed}"
            )
            check_pair(*parts)
        fixed([table[task, i, 32]["a", "a"] for i in seeds(task)], ["truth"])
    return table


def direction(r):
    return {
        "mse": r["full_mse"],
        "bias_squared": r["full_bias"] ** 2,
        "variance": r["full_mse"] - r["full_bias"] ** 2,
        "fit_mse": r["fit_bias"] ** 2 + r["fit_diagonal"] + r["fit_cross"],
        **{k: r[k] for k in [*PARTS, *REFERENCE, *SETUP, *DEPLOY]},
    }


def mean_rows(rows):
    return {k: fmean(r[k] for r in rows) for k in rows[0]}


def per_seed(cell):
    # Average risks within the two directions. Only the ensemble combines
    # their predictions before taking a square.
    arms = {
        name: mean_rows([direction(cell[a]) for a in group])
        for name, group in GROUPS.items()
    }
    model_a = cell["a", "a"]
    one = [cell[a] for a in GROUPS["same"]]
    for name, rows, count in (("one", one, 1), ("ensemble", [model_a], 2)):
        mse = fmean(r[f"{name}_mse"] for r in rows)
        bias2 = fmean(r[f"{name}_bias"] ** 2 for r in rows)
        arms[name] = {
            "mse": mse,
            "bias_squared": bias2,
            "variance": mse - bias2,
            "model_draws": count * model_a["model_draws"],
            **dict.fromkeys(SETUP[1:], 0),
            "deploy_real": 1,
            "deploy_sim": 0,
            "deploy_leaves": model_a["ensemble_leaves"] * count / 2,
        }
    pair = {
        **{f"{a}_{b}": cell[a, b]["full_mse"] for a, b in ARMS},
        "one_a": one[0]["one_mse"],
        "one_b": one[1]["one_mse"],
        **{name: data["mse"] for name, data in arms.items()},
        **{f"cross_{k}": arms["cross"][k] for k in REFERENCE},
    }
    for left, right in COMPARISONS:
        pair[f"{left}_minus_{right}"] = pair[left] - pair[right]
    return pair, arms


def paired(rows, left, right):
    a, b = [r[left] for r in rows], [r[right] for r in rows]
    delta = [x - y for x, y in zip(a, b, strict=True)]
    tol = [1e-12 * (1 + abs(x) + abs(y)) for x, y in zip(a, b, strict=True)]
    wins = sum(d < -t for d, t in zip(delta, tol, strict=True))
    losses = sum(d > t for d, t in zip(delta, tol, strict=True))
    mean, se = fmean(delta), stdev(delta) / math.sqrt(len(delta))
    worst = max(delta)
    return {
        "method": left,
        "control": right,
        "seeds": len(rows),
        "mse": fmean(a),
        "control_mse": fmean(b),
        "delta": mean,
        "se": se,
        "mean_plus_2se": mean + 2 * se,
        "median": median(delta),
        "wins": wins,
        "ties": len(rows) - wins - losses,
        "losses": losses,
        "worst": worst,
        "worst_seed": rows[delta.index(worst)]["seed"],
    }


def summarize(table):
    pairs, summary, arms = [], [], []
    for task in DRAWS:
        for n in PREFIXES:
            key = {"task": task, "train": n}
            batch = []
            totals = defaultdict(list)
            for seed in seeds(task):
                pair, results = per_seed(table[task, seed, n])
                batch.append({**key, "seed": seed, **pair})
                for name, results_row in results.items():
                    totals[name].append(results_row)
            pairs.extend(batch)
            for left, right in COMPARISONS:
                summary.append({**key, **paired(batch, left, right)})
            for name, rows in totals.items():
                arms.append({**key, "method": name, **mean_rows(rows)})
    return {"pairs": pairs, "summary": summary, "arms": arms}


def passes(summary):
    keep = [
        r
        for r in summary
        if (r["train"], r["method"], r["control"]) == (512, "cross", "ensemble")
    ]
    require(
        len(keep) == len(DRAWS) and {r["task"] for r in keep} == set(DRAWS),
        "incomplete screen",
    )
    return all(r["mean_plus_2se"] < 0 for r in keep)


def work(table):
    # Each pair of fits, set of labels and calibration prefix is paid once.
    result = defaultdict(int)
    for task in DRAWS:
        for seed in seeds(task):
            cell = table[task, seed, 512]
            result["model_draws"] += cell["a", "b"]["model_draws"]
            result["label_steps"] += cell["a", "a"]["label_steps"]
            result["real"] += cell["real", "a"]["train_real"]
            result["sim"] += sum(cell[i, i]["train_sim"] for i in ("a", "b"))
            # Each critic sees its first leaf once across three suffixes.
            # Also show the eager forecast's per-transition table accesses.
            result["shared_leaves"] += (
                sum(r["train_leaves"] for r in cell.values()) - 4 * 512
            )
            result["table_entries"] += sum(
                r["train_real"] + r["train_sim"] for r in cell.values()
            )
    return dict(result)


def archive(name, rows, write):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = HERE / f"coupling-{name}.csv"
    expected = buf.getvalue().encode()
    if write:
        path.write_bytes(expected)
    require(path.read_bytes() == expected, f"changed {path.name}")
    print(path.name, len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as source:
        table = load(source)
    results = summarize(table)
    print("screen", passes(results["summary"]), "shared work", work(table))
    for name, rows in results.items():
        archive(name, rows, args.write)


if __name__ == "__main__":
    main()
