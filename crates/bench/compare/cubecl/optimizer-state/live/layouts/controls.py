"""Archive paired GPU controls and check the exported measurements offline.

Use `save --raw` to rebuild every input cell from its trial JSON. Summary mode checks the overlap between exports. Reconstructing confidence intervals, Holm tests, and deletion ranges requires the original samples.
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "training"))
import control_evidence as evidence
import control_table as table

TABLES = ("timings", "evidence", "memory")
LABELS = ("candidate", "reference")
KEY = ("trial", "task", "method", "seed")
OPS = ("train", "infer")
MEMORY = (
    "peak_mib",
    "resident_mib",
    "anonymous_mib",
    "anon_huge_mib",
    "gpu_resident_mib",
)
CONTEXT = {"phase", *evidence.CONTEXT} - {"op", "mode", "peer", "repeat"}
FIT = {
    "boundary",
    "transfer_model",
    "jax_unroll",
    "static",
    "compact",
    "powi",
    "jax_controls",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(folder):
    result = {}
    for name in TABLES:
        with (folder / f"{name}.csv").open(newline="") as source:
            reader = csv.DictReader(source, strict=True)
            fields = reader.fieldnames or []
            rows = list(reader)
        require(
            rows and len(set(fields)) == len(fields),
            f"empty or duplicate {name} header",
        )
        require(
            all(None not in r and None not in r.values() for r in rows),
            f"ragged {name}",
        )
        result[name] = rows
    return result


def rebuild(folder, trials, phase):
    """Use both upstream exporters with their original precision."""
    paths = sorted(folder.glob("*.json"))
    require({p.stem for p in paths} == trials, "incomplete trial set")
    rebuilt = {name: [] for name in TABLES}
    for path in paths:
        for name in TABLES:
            if name == "evidence":
                rows = evidence.rows(path, 0.05)
            else:
                rows = table.rows(path, phase, memory=name == "memory")
            for row in rows:
                if name != "evidence":
                    row = {k: table.cell(v) for k, v in row.items()}
                rebuilt[name].append(
                    {k: "" if v is None else str(v) for k, v in row.items()}
                )
    return rebuilt


def labels(pair):
    require(re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+", pair), f"invalid contrast {pair}")
    return dict(zip(LABELS, pair.split("/"), strict=True))


def merge(panels, raw=False):
    def counts(data):
        return Counter(tuple(sorted(r.items())) for r in data)

    merged = {name: [] for name in TABLES}
    seen = set()
    for panel in panels:
        require(len(panel) >= 2, "need a source directory and a candidate/reference")
        source, default, *overrides = panel
        inputs = read(Path(source))
        trials = {r["trial"] for r in inputs["timings"]}
        require(not seen & trials, "duplicate trial across panels")
        seen.update(trials)
        mapping = {}
        for item in overrides:
            trial, _, pair = item.partition("=")
            require(
                trial in trials and trial not in mapping,
                f"unknown or repeated trial {trial}",
            )
            mapping[trial] = labels(pair)
        base = labels(default)
        if raw:
            expected = rebuild(Path(source), trials, inputs["timings"][0]["phase"])
        for name, rows in inputs.items():
            if raw:
                require(
                    counts(rows) == counts(expected[name]),
                    f"{source}/{name} differs from JSON",
                )
            for row in rows:
                require(not row.keys() & set(LABELS), "input already labelled")
                tagged = mapping.get(row["trial"], base) | row
                if merged[name]:
                    require(
                        tagged.keys() == merged[name][0].keys(),
                        f"different {name} columns",
                    )
                merged[name].append(tagged)
    return merged


def index(rows, *columns):
    items = {}
    for row in rows:
        key = tuple(row[k] for k in KEY + columns)
        require(key not in items, f"duplicate row {key}")
        items[key] = row
    return items


def check(row, **fields):
    for k, value in fields.items():
        require(row[k] == str(value), f"mismatched {k}")


def same(left, right, fields):
    check(left, **{k: right[k] for k in fields})


def number(row, k):
    value = float(row[k])
    require(math.isfinite(value), f"nonfinite {k}")
    return value


def timing(row):
    n = int(row["blocks"])
    require(n > 1 and int(row["repeat"]) > 0, "missing measurements")
    check(
        row,
        sample="process",
        isolated=True,
        repeat_check=True,
        checks=True,
        clocks_matched=n,
        clocks_missing=0,
        clocks_limit=0,
    )
    units = int(row["steps"]) * int(row["batch"]) if row["op"] == "train" else None
    for side in ("rust", "peer"):
        med = number(row, side + "_median_us")
        require(0 < med <= number(row, side + "_p95_us"), "invalid timing")
        work = med * number(row, side + "_per_second") / 1e6
        if units is None:
            units = round(work)  # The inference input count is absent from the CSV.
        require(
            units > 0 and math.isclose(work, units, rel_tol=1.1e-6),
            "invalid throughput",
        )
        for k in ("first_ms", "setup_ms"):
            require(number(row, side + "_" + k) > 0, f"invalid {k}")
        wait = number(row, side + "_runnable_median")
        require(
            0 <= wait <= number(row, side + "_runnable_max") <= 1, "scheduler share"
        )
        require(number(row, side + "_repeat_dq") >= 0, "invalid repeat check")
    for k in ("mean_delta", "start_delta", "q_rmse_delta"):
        number(row, k)
    require(number(row, "max_abs_q") >= 0, "invalid Q gap")
    if row["op"] == "train":
        require(
            min(number(row, k) for k in ("max_abs_weight", "max_abs_loss")) >= 0,
            "invalid fit gap",
        )
    else:
        require(not any(row[k] for k in FIT), "fit metadata on inference")


def metric(row, test, count):
    same(row, test, (*LABELS, *evidence.CONTEXT))
    key = test["metric"]
    point = number(test, "paired_ratio")
    holm = number(test, "legacy_holm")
    check(
        test,
        gated=True,
        family_size=count,
        legacy_regression=holm <= 0.05,
        margin=0.05,
        limit=1.05,
    )
    check(row, **{key + "_ratio": table.cell(point), key + "_holm_p": table.cell(holm)})
    require(0 <= holm <= 1, "invalid Holm probability")
    low, high = number(test, "family_low"), number(test, "family_high")
    require(0 < low <= point <= high, "invalid family interval")
    left, right = number(row, key + "_low"), number(row, key + "_high")
    require(
        float(table.cell(low))
        <= left
        <= float(row[key + "_ratio"])
        <= right
        <= float(table.cell(high)),
        "invalid interval",
    )
    lo, hi = number(test, "drop_one_low"), number(test, "drop_one_high")
    require(0 < lo <= hi, "invalid deletion range")
    # Each pooled time was independently rounded to seven significant digits.
    ratio = float(row[f"rust_{key}_us"]) / float(row[f"peer_{key}_us"])
    pooled = number(test, "pooled_ratio")
    require(math.isclose(ratio, pooled, rel_tol=1.1e-6), "inconsistent pooled ratio")
    # Only raw samples can verify the bounds used in this decision.
    status = "unresolved"
    if row["program"] == row["comparison"]:
        status = "control"
    elif int(row["repeat"]) >= 20:
        if low > 1.05:
            status = "outside"
        elif max(high, pooled, hi) <= 1.05:
            status = "within"
    check(test, status=status)


def memory(train, infer, sample):
    same(train, sample, (*LABELS, *CONTEXT))
    jax = train["reference"] == "jax"
    field = sample["metric"]
    expected = {
        "peer": "jax" if jax else "reference",
        "scope": "worker_high_water" if field == "peak_mib" else "after_both",
        **dict.fromkeys(
            ("workers_per_side", "rust_observed", "peer_observed", "paired_observed"),
            train["blocks"],
        ),
    }
    for mode, row in (("engine", train), ("inference", infer)):
        expected[mode] = row["mode"]
        expected["peer_" + mode] = "" if jax else row["peer"]
        expected[row["op"] + "_repeat"] = row["repeat"]
    check(sample, **expected)
    for side in ("rust", "peer"):
        peak = f"{side}_max_mib"
        size = number(sample, peak)
        require(
            size > 0 or (size == 0 and sample["status"] == "zero"), "invalid memory"
        )
        if field in {"peak_mib", "gpu_resident_mib"}:
            key = side + ("_rss_mib" if field == "peak_mib" else "_gpu_mib")
            require(
                sample[peak] == train[key] == infer[key], "inconsistent memory maximum"
            )
    if sample["status"] == "zero":
        require(not sample["paired_ratio"], "ratio with zero memory sample")
    else:
        require(
            sample["status"] == "paired" and number(sample, "paired_ratio") > 0,
            "missing memory pairs",
        )


def validate(data):
    times = index(data["timings"], "op")
    tests = index(data["evidence"], "op", "metric")
    counters = index(data["memory"], "metric")
    counts = Counter(r["trial"] for r in times.values())
    trials = {}
    programs = {}
    for key in dict.fromkeys(k[:-1] for k in times):
        try:
            train, infer = (times.pop((*key, op)) for op in OPS)
            same(
                train,
                infer,
                (*LABELS, *(CONTEXT - FIT), "row_losses", "peer_row_losses"),
            )
            trial = trials.setdefault(key[0], train)
            same(
                train,
                trial,
                (*LABELS, "phase", "program", "comparison", "worker", "device"),
            )
            labels(train["candidate"] + "/" + train["reference"])
            # Keep each binary's label even when it becomes a reference.
            jax = train["reference"] == "jax"
            for field in ("program", "worker" if jax else "comparison", "replay"):
                require(re.fullmatch("[a-f0-9]{12}", train[field]), f"bad {field}")
            for side, field in zip(LABELS, ("program", "comparison"), strict=True):
                if side == "reference" and jax:
                    continue
                label = programs.setdefault(train[field], train[side])
                require(label == train[side] != "jax", "inconsistent layout label")
            for row in (train, infer):
                require(
                    jax == (row["peer"] == "jax") == bool(row["worker"]), "wrong peer"
                )
                if not jax:
                    check(row, peer=row["mode"])
                timing(row)
                for m in evidence.METRICS:
                    metric(
                        row,
                        tests.pop((*key, row["op"], m)),
                        counts[key[0]] * len(evidence.METRICS),
                    )
            for field in MEMORY:
                memory(train, infer, counters.pop((*key, field)))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{key} missing or invalid measurement ({exc})") from exc
    require(
        trials and not (times or tests or counters), "empty archive or unpaired rows"
    )


def summarize(data, by_trial=False):
    validate(data)
    groups = defaultdict(list)
    for row in data["evidence"]:
        name = row["candidate"] + "/" + row["reference"]
        if by_trial:
            name += " " + row["trial"]
        groups[name].append(row)
    output = {"rows": {k: len(v) for k, v in data.items()}, "contrasts": {}}
    for name, rows in groups.items():
        group = output["contrasts"][name] = {}
        for op in OPS:
            for m in evidence.METRICS:
                selection = [r for r in rows if r["op"] == op and r["metric"] == m]
                ratios = [float(r["paired_ratio"]) for r in selection]
                pooled = [float(r["pooled_ratio"]) for r in selection]
                group[op + "_" + m] = {
                    "paired_range": [min(ratios), max(ratios)],
                    "pooled_range": [min(pooled), max(pooled)],
                    "holm_slowdowns": sum(
                        r["legacy_regression"] == "True" for r in selection
                    ),
                    "margin": Counter(r["status"] for r in selection),
                }
    return output


def write(dest, data):
    dest.mkdir(parents=True)
    for name, rows in data.items():
        with (dest / f"{name}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    save = sub.add_parser("save", help="merge verified exports into a new directory")
    save.add_argument(
        "--panel",
        nargs="+",
        action="append",
        required=True,
        help="DIR CANDIDATE/REFERENCE [TRIAL=CANDIDATE/REFERENCE ...]",
    )
    save.add_argument(
        "--raw", action="store_true", help="also verify every source JSON"
    )
    for parser in (save, sub.add_parser("summary", help="check the archived CSVs")):
        parser.add_argument("folder", type=Path)
        parser.add_argument("--by-trial", action="store_true")
    args = cli.parse_args()
    try:
        data = merge(args.panel, args.raw) if args.cmd == "save" else read(args.folder)
        result = summarize(data, args.by_trial)
        if args.cmd == "save":
            write(args.folder, data)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, csv.Error) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
