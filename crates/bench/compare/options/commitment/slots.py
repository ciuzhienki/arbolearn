"""Check the alias interventions and summarize paired policy effects."""

import argparse
import csv
import io
import math
from collections import Counter
from pathlib import Path

from commitment import LAYOUTS, TASKS, estimate, evaluate, key, require, score


def live(task):
    layout = task.split("-")[1]
    cliff = layout == "cliff"
    return {
        key(cliff, s)
        for s in range(37 if cliff else 24)
        if cliff or s not in (11, LAYOUTS[layout])
    }


def physical(r, field):
    return r[field].replace("4", r["label"])


def finalists(r, arm, i):
    mask = int(r[arm + "_cut"][i], 32)
    return frozenset(
        int(r["label"]) if a == 4 else a for a in range(5) if mask & (1 << a)
    )


def check(r):
    task, block = r["task"], int(r["block"])
    keys = live(task)
    size = 60 if task.endswith("cliff") else 24
    require(
        int(r["first"]) == 100_000 * block and int(r["episodes"]) == 4096, "seed or fit"
    )
    require(
        4096 <= int(r["steps"]) <= 4096 * 64 and int(r["outcomes"]) >= 4 * len(keys),
        "log size",
    )
    require(int(r["visits"]) == 16 and int(r["roots"]) == len(keys), "root budget")
    error = 0.0
    for arm in "pwsxr":
        require(0 < int(r[arm + "_rows"]) <= 16 * len(keys), "recurrent count")
        cut = r[arm + "_cut"]
        require(
            len(cut) == size and {i for i, m in enumerate(cut) if m != "x"} == keys,
            "cut keys",
        )
        for field, value in [("all", "ja"), ("pair", "jp"), ("play", "j")]:
            field = arm + "_" + field
            policy = r[field]
            require(
                len(policy) == size
                and {i for i, m in enumerate(policy) if m != "x"} == keys,
                "policy keys",
            )
            for k in keys:
                width = 5 if arm in "sx" and k < 10 else 4
                mask = int(cut[k], 32)
                a = int(policy[k])
                require(
                    mask.bit_count() == 2 and mask < 1 << width and 0 <= a < width,
                    "bad slots",
                )
                require(value == "ja" or (mask & (1 << a)), "played outsider")
            ref = evaluate(task, physical(r, field), False)[0]
            diff = abs(score(r, arm + "_" + value) - ref)
            require(diff <= 1e-10 * (1 + abs(ref)), f"{field} score error {diff}")
            error = max(error, diff)
    return error


def read(path, blocks, tasks=TASKS):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    expected = {
        (t, b, l) for t in tasks for b in blocks for l in ("2", "013"[(b - 221) % 3])
    }
    require(
        len(rows) == len(expected)
        and {(r["task"], int(r["block"]), r["label"]) for r in rows} == expected,
        "incomplete panel",
    )
    frozen = {}
    worst = 0.0
    for r in rows:
        view = {
            k: v
            for k, v in r.items()
            if k.startswith("p_") or k in ("steps", "outcomes")
        }
        require(
            frozen.setdefault((r["task"], r["block"]), view) == view, "changed baseline"
        )
        try:
            worst = max(worst, check(r))
        except Exception as exc:
            raise ValueError(
                f"{r['task']} {r['block']} label {r['label']}: {exc}"
            ) from exc
    print(path.name, len(rows), "max_error", worst)
    return rows


def contrasts(r):
    p, w, s, x, t = (score(r, a + "_j") for a in "pwsxr")
    unrestricted = score(r, "x_ja") - score(r, "r_ja")
    pair = score(r, "x_jp") - score(r, "r_jp")
    return {
        "extra": (x - p, p),
        "weight": (w - p, p),
        "split": (s - p, p),
        "interaction": (x - w - s + p, p),
        "inside": (t - p, p),
        "root": (x - t, t),
        "all": (unrestricted, score(r, "r_ja")),
        "cut": (pair - unrestricted, t),
        "play": (x - t - pair, t),
    }


def event(r, name):
    d, base = contrasts(r)[name]
    epsilon = 1e-10 * (1 + abs(base))
    return int(d > epsilon) - int(d < -epsilon)


def summary(rows):
    for panel in (221, 229):
        for task in TASKS:
            for label in ("right", "rotate"):
                cases = [
                    r
                    for r in rows
                    if r["task"] == task
                    and panel <= int(r["block"]) < panel + 8
                    and (r["label"] == "2") == (label == "right")
                ]
                require(len(cases) == 8, "wrong panel size")
                out = {"panel": panel, "task": task, "label": label, "n": len(cases)}
                for arm in "pwsxr":
                    out[arm + "_j"] = estimate([score(r, arm + "_j") for r in cases])[0]
                    out[arm + "_rows"] = sum(int(r[arm + "_rows"]) for r in cases)
                roots = [(r, i) for r in cases for i in live(task)]
                out["roots"] = len(roots)
                out["collapsed"] = sum(len(finalists(r, "x", i)) == 1 for r, i in roots)
                out["changed_cut"] = sum(
                    finalists(r, "x", i) != finalists(r, "r", i) for r, i in roots
                )
                changed = [
                    (r, i)
                    for r, i in roots
                    if physical(r, "x_play")[i] != physical(r, "r_play")[i]
                ]
                out["changed_play"] = len(changed)
                missing = [
                    (r, i)
                    for r, i in changed
                    if int(physical(r, "x_play")[i]) not in finalists(r, "r", i)
                ]
                out["eliminated"] = len(missing)
                out["eliminated_best"] = sum(
                    physical(r, "r_all")[i] == physical(r, "x_play")[i]
                    for r, i in missing
                )
                for name in contrasts(cases[0]):
                    ds = [contrasts(r)[name][0] for r in cases]
                    out[name], out[name + "_se"] = estimate(ds)
                    counts = Counter(event(r, name) for r in cases)
                    out[name + "_up"] = counts[1]
                    out[name + "_down"] = counts[-1]
                    out[name + "_min"] = min(ds)
                    out[name + "_block"] = cases[ds.index(min(ds))]["block"]
                require(
                    math.isclose(
                        out["extra"],
                        out["weight"] + out["split"] + out["interaction"],
                        abs_tol=1e-10,
                        rel_tol=0.0,
                    ),
                    "factorial contrasts",
                )
                require(
                    math.isclose(
                        out["extra"],
                        out["inside"] + out["all"] + out["cut"] + out["play"],
                        abs_tol=1e-10,
                        rel_tol=0.0,
                    ),
                    "readout contrasts",
                )
                yield out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--write", action="store_true")
    opts = cli.parse_args()
    data = read(opts.folder / "first.csv", range(221, 229)) + read(
        opts.folder / "second.csv", range(229, 237)
    )
    results = list(summary(data))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, results[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    target = opts.folder / "summary.csv"
    if opts.write:
        target.write_text(buffer.getvalue())
    require(target.read_bytes() == buffer.getvalue().encode(), "summary mismatch")
    print("summary", len(results))
