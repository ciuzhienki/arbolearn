"""Check structured output and summarize the deterministic teaching work and descriptive timings."""

import argparse
import json
import math
import re
import struct
from collections import Counter
from pathlib import Path
from statistics import median

from capture import MODES, ORDERS, hashv, read_records, schedule

HERE = Path(__file__).resolve().parent

MAP = "SFFFFHFHFFFHHFFG"
LIVE = [i for i, t in enumerate(MAP) if t not in "HG"]


def assert_finite(vals, typ="d"):
    code = "Q" if typ == "d" else "I"
    for i in vals:
        assert math.isfinite(struct.unpack("<" + typ, struct.pack("<" + code, i))[0])


def hashj(v):
    return hashv(json.dumps(v, separators=(",", ":")).encode())


def decode(raw, mode):
    records = list(map(json.loads, raw.splitlines()))
    runners = [r["runner"] for r in records if "runner" in r]
    steps = [r["step"] for r in records if "step" in r]
    fits = [r["fit"] for r in records if "fit" in r]
    assert len(records) == len(runners) + len(steps) + len(fits)
    assert (
        len(runners) == 8 and len(steps) == 1024 and len(fits) == 1 + (mode == "audit")
    )
    previous = [0] * 8
    elapsed_by_lane = [0] * 8
    distinct = [set() for _ in range(128)]
    reports = {}
    ends = Counter()
    for i, (wave, lane, obs, action, end, reward, discount, nxt, rep) in enumerate(
        steps
    ):
        assert (wave, lane) == divmod(i, 8)
        state, legal = obs
        assert (
            state == previous[lane]
            and state in LIVE
            and legal == [0, 1, 2, 3]
            and action in legal
        )
        assert end in (0, 1, 2)
        ends[end] += 1
        child, following = nxt
        assert 0 <= child < 16 and (child not in LIVE) == (end == 1)
        assert following == ([] if end == 1 else legal)
        assert reward == (0x3FF0000000000000 if MAP[child] == "G" else 0)
        assert_finite([discount])
        distinct[wave].add(state)
        elapsed_by_lane[lane] = 0 if end else elapsed_by_lane[lane] + 1
        previous[lane] = 0 if end else child
        assert reports.setdefault(state, (action, rep)) == (action, rep)
        visits, value, pi, qbar, q = rep
        assert (
            len(visits) == 4
            and sum(visits) == 32
            and len(value) == len(qbar) == 1
            and len(pi) == len(q) == 4
        )
        assert all(isinstance(x, int) and x >= 0 for x in visits)
        assert_finite(value + pi + qbar + q)
    for i, r in enumerate(runners):
        obs, elapsed, limit, reset, *rng = r
        assert len(rng) == 3 and all(len(s) == 4 and any(s) for s in rng)
        assert (elapsed, limit, reset) == (elapsed_by_lane[i], 100, False)
        assert obs == [previous[i], [0, 1, 2, 3]]
    seen = sorted(reports)
    missing = sorted(set(LIVE) - set(seen))
    assert missing == [3]
    for index, (rows, losses, params, outputs) in enumerate(fits):
        want = seen if mode == "audit" and index == 0 else LIVE
        assert len(rows) == len(want)
        for state, (x, legal, pi, v) in zip(want, rows, strict=True):
            assert x == [0x3F800000 if i == state else 0 for i in range(16)]
            assert legal == [0, 1, 2, 3] and len(pi) == 4 and len(v) == 1
            assert_finite(pi + v)
            if state in reports:
                assert [pi, v] == reports[state][1][2:4]
        assert len(losses) == 160 and len(params) == 709 and len(outputs) == 11
        assert_finite(losses, "f")
        assert_finite(params)
        for policy, value in outputs:
            assert len(policy) == 4 and len(value) == 1
            assert_finite(policy + value)
    return {
        "seen": seen,
        "uniform_waves": sum(len(d) == 1 for d in distinct),
        "solves_if_compacted_per_wave": sum(map(len, distinct)) + len(missing),
        "missing": missing,
        "end_counts": dict(ends),
        "steps_sha": hashj(steps),
        "runners_sha": hashj(runners),
        "fits": [
            {
                "targets": len(t),
                "targets_sha": hashj(t),
                "losses_sha": hashj(l),
                "params_sha": hashj(p),
                "predictions_sha": hashj(z),
            }
            for t, l, p, z in fits
        ],
    }


def summarize(rows):
    def fields(r):
        t = r["times"]
        prepare = t["prior"] + t["post"] + t["supplement"] + t.get("filter", 0)
        subtotal = prepare + t["startup"] + t["collect"] + t["shutdown"]
        return {
            "common": t["common"],
            "prepare": prepare,
            "startup": t["startup"],
            "collect": t["collect"],
            "shutdown": t["shutdown"],
            "teacher": subtotal,
            "with_common": subtotal + t["common"],
            "wall": r["elapsed_ns"],
            "cpu": r["cpu_ns"],
        }

    series = {a: [fields(r) for r in rows if r["arm"] == a] for a in "ABR"}
    assert all(len(s) == 6 for s in series.values())
    result = {}
    for metric in series["A"][0]:
        cell = {}
        for a, s in series.items():
            v = [x[metric] / 1e6 for x in s]
            cell[a] = [min(v), median(v), max(v)]
        for arm in "AR":
            ratios = [
                b[metric] / x[metric]
                for b, x in zip(series["B"], series[arm], strict=True)
            ]

            groups = [[], []]
            for ratio, order in zip(ratios, ORDERS, strict=True):
                groups[int(order.index("B") > order.index(arm))].append(ratio)
            cell["B/" + arm] = [median(ratios), median(groups[0]), median(groups[1])]
        result[metric] = cell
    return result


def review(files):
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    info = json.loads(files.pop("finished.json"))
    start = json.loads(files.pop("start.json"))
    assert start == {
        k: v
        for k, v in info.items()
        if k not in ("count", "wall_ns", "workers_by_schedule")
    }
    assert (
        len(set(info["affinity"])) == 2
        and info["nice"] == 15
        and 0 < info["wall_ns"] <= 180 * 10**9
    )
    assert set(info["thread_env"].values()) == {"1"}
    calls = list(map(json.loads, files.pop("calls.jsonl").splitlines()))

    assert info["count"] == len(calls) == 69
    expected = {}
    traces = {}
    starts = 0
    for i, (r, entry) in enumerate(zip(calls, schedule(), strict=True)):
        assert r["id"] == i and r["exit"] == 0 and r["empty_group"]
        assert tuple(r[k] for k in ("kind", "mode", "arm", "block", "at")) == entry
        kind, mode, *_ = entry
        assert 0 < r["elapsed_ns"] <= 45 * 10**9 and r["cpu_ns"] > 0
        src = f"{i:02d}"
        stdout = files.pop(src + ".out")
        err = files.pop(src + ".err")
        assert hashv(stdout) == r["stdout_sha"]
        if kind != "plain":
            [phases] = re.findall(rb"^PHASE (.+)$", err, re.MULTILINE)
            err = re.sub(rb"^PHASE .+\n", b"", err, flags=re.MULTILINE)
            assert json.loads(phases) == [list(item) for item in r["times"].items()]
            assert all(isinstance(v, int) and v >= 0 for v in r["times"].values())
            keys = ["common", "prior", "startup", "collect", "shutdown", "post"]
            if mode == "audit":
                keys += ["filter", "first_fit_and_audit"]
            assert (
                list(r["times"]) == keys + ["supplement"]
                and 0 < sum(r["times"].values()) < r["elapsed_ns"]
            )
        assert stdout and not err
        assert expected.setdefault(mode, (stdout, err)) == (stdout, err)
        if kind == "trace":
            raw = files.pop(src + ".trace")
            assert hashv(raw) == r["trace_sha"]
            rec = decode(raw, mode)
            assert traces.setdefault(mode, rec) == rec
            expected_count = 0 if mode == "local" else 8
            assert r["workers"] == expected_count
            if expected_count:
                assert files.pop(src + ".workers") == b"W" * 8
                starts += 8
    assert not files
    assert expected["local"] == expected["default"]
    assert traces["local"] == traces["default"]
    common = traces["local"]
    assert traces["audit"] | {"fits": traces["audit"]["fits"][1:]} == common
    assert starts == 48 and info["workers_by_schedule"] == 368
    solve = 1024 + len(common["missing"])
    cache = len(LIVE)
    assert 1 - cache / solve >= 0.95
    return {
        "identity": traces["audit"],
        "starts_in_traces": starts,
        "all_starts_by_design": 368,
        "total_schedule_s": info["wall_ns"] / 1e9,
        "cpu_s": sum(r["cpu_ns"] for r in calls) / 1e9,
        "solves": [solve, cache, cache],
        "visits": [solve * 32, cache * 32, cache * 32],
        "fraction_saved": 1 - cache / solve,
        "ms": {
            m: summarize([r for r in calls if r["mode"] == m and r["kind"] == "time"])
            for m in MODES
        },
    }


def render(result):
    data = result.pop("ms")
    columns = [f"{a}_{k}_ms" for a in "ABR" for k in ("min", "median", "max")]
    columns += [f"B_over_{a}_{k}" for a in "AR" for k in ("all", "B_first", "B_last")]
    lines = ["\t".join(["mode", "clock", *columns])]
    for mode, cells in data.items():
        for clock, cell in cells.items():
            vals = [
                f"{v:.6f}" for key in ("A", "B", "R", "B/A", "B/R") for v in cell[key]
            ]
            lines.append("\t".join([mode, clock, *vals]))
    return {
        "identity.json": json.dumps(result, indent=2) + "\n",
        "summary.tsv": "\n".join(lines) + "\n",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument(
        "--fresh", type=Path, help="write a new run's summaries to a fresh directory"
    )
    args = p.parse_args()
    path = args.raw / "records.tar.gz"
    if (
        args.fresh is None
        and hashv(path.read_bytes())
        != "a09ab014de3b18e0f1ca9672486f4f6040afd3d747a5389b2524205f5c8fa552"
    ):
        raise ValueError("use --fresh for another collection")
    tables = render(review(read_records(path)))
    if args.fresh:
        args.fresh.mkdir(parents=True)
    for name, text in tables.items():
        if args.fresh:
            (args.fresh / name).write_bytes(text.encode())
        elif (HERE / name).read_bytes() != text.encode():
            raise ValueError(name)
    print("Verified all three modes, both examples and the independent lookup.")
