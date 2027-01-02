"""Verify Student traces against paired fits and export the untimed trajectory.

Repeat --traces LABEL PATH and --pairs LABEL PATH for each build. A timed
input may be a report bundle, a directory of bundles, or the runner's
run.json and pair-*.json directory. --index selects export.py's pairs.csv.
Run without --write to compare both tables byte for byte.

same_weights compares the full error reports including individual layers.
Only the final checkpoint carries fingerprints of the parameter arrays.
"""

import argparse
import csv
import io
import math
from collections import defaultdict
from pathlib import Path

import export
import trace_student as trace

check = export.check_student
HERE = Path(__file__).resolve().parent
ERROR = (
    "count",
    "max_index",
    "max_abs",
    "relative_l2",
    "rmse",
    "rust_at_max",
    "jax_at_max",
)
NORMS = (
    "grad_a_l2",
    "grad_b_l2",
    "delta_l2",
    "control_a_l2",
    "control_b_l2",
    "switch_a_l2",
    "switch_b_l2",
    "common_a_l2",
    "common_b_l2",
)
COUNTS = ("sites", "flips", "at_zero")


def nonnegative(value):
    return type(value) in (float, int) and 0 <= value < math.inf


def check_error(error, start, size):
    i = error["max_index"]
    if (
        type(i) is not int
        or not start <= i < start + size
        or type(error["count"]) is not int
        or error["count"] != size
        or not nonnegative(error["max_abs"])
        or not nonnegative(error["rmse"])
        or not nonnegative(error.get("relative_l2", 0))
        or error["max_abs"] != abs(error["rust_at_max"] - error["jax_at_max"])
    ):
        raise ValueError("inconsistent error or peak index")


def peak_layer(work, weights):
    """The weight indices in every layer use the full Burn parameter layout."""
    layout = dict(check._layers(work["width"], work["blocks"]))
    layers = weights["layers"]
    if layers.keys() != layout.keys():
        raise ValueError("incomplete weight layers")
    start = 0
    for name, size in layout.items():
        check_error(layers[name], start, size)
        start += size
    check_error(weights, 0, start)
    name = max(layout, key=lambda k: layers[k]["max_abs"])
    for field in ("max_abs", "max_index", "rust_at_max", "jax_at_max"):
        if weights[field] != layers[name][field]:
            raise ValueError("inconsistent weight peak")
    return name


def probe(work, step, data):
    if (
        type(data["update"]) is not int
        or data["update"] != step + 1
        or step >= work["steps"]
    ):
        raise ValueError("misaligned next batch")
    if {k for k in data if k.endswith("_l2")} != set(NORMS) or any(
        not nonnegative(data[k]) for k in NORMS
    ):
        raise ValueError("invalid gradient norm")
    if not all(math.isfinite(data[k]) for k in ("loss_a", "loss_b")):
        raise ValueError("invalid probe loss")
    # A separate value batch doubles the leading dimension. Count the
    # stem and both activations in each residual block.
    n = work["batch"] * 64 * work["width"] * (1 + work["separate_values"])
    if data["sites"] != [n] * (1 + 2 * work["blocks"]):
        raise ValueError("invalid ReLU layout")
    for values in zip(*(data[k] for k in COUNTS), strict=True):
        sites, flips, zeros = values
        if not all(type(v) is int for v in values) or not 0 <= zeros <= flips <= sites:
            raise ValueError("invalid derivative mask counts")
    row = {k: data[k] for k in ("update", "loss_a", "loss_b", *NORMS)}
    for k in COUNTS:
        row[k] = "|".join(map(str, data[k]))
        row[f"total_{k}"] = sum(data[k])
    return row


def checkpoints(metrics):
    points = metrics["checkpoints"]
    if not points or len(points) != metrics["workload"]["groups"]:
        raise ValueError("incomplete trajectory")
    return points


def verify_losses(points, group, arms):
    for index, p in enumerate(points, 1):
        j = index * group
        i = j - group
        actual = check.loss_error(
            arms["rust"]["losses"][i:j], arms["jax"]["losses"][i:j], i
        )
        if p["losses"] != actual:
            raise ValueError("group errors differ from the loss history")


def verify_timed(metrics, timed, index):
    count = trace.verify_fit(metrics, timed)
    if metrics.get("matched_pairs", count) != count or int(index["pairs"]) != count:
        raise ValueError("inconsistent timed pair count")
    work = metrics["workload"]
    flag = "deterministic_ops_requested"
    if index.get(flag) and str(metrics[flag]) != index[flag]:
        raise ValueError("incorrect indexed XLA settings")
    for key in ("program_sha256", "record_sha256"):
        if metrics[key] != index[key] or not check._sha256(index[key]):
            raise ValueError("incorrect indexed digest")
    for k in (
        "width",
        "blocks",
        "batch",
        "steps",
        "group_steps",
        "separate_values",
        "augmentation",
    ):
        if index[k] != ("" if work[k] is None else str(work[k])):
            raise ValueError("incorrect indexed workload")
    for name, hashes in metrics["f32_sha256"].items():
        for k, value in hashes.items():
            if index[f"{name}_{k}_sha256"] != value:
                raise ValueError("incorrect indexed f32 digest")
    points = checkpoints(metrics)
    for pair in timed["pairs"]:
        verify_losses(points, work["group_steps"], pair["arms"])
        if points[-1]["weights"] != pair["accuracy"]["final"]:
            raise ValueError("final weight summary differs from timed fit")
    return count


def trajectory(label, metrics, fit, pairs):
    """Only the timed group size must reproduce the independent fit."""
    work = metrics["workload"]
    group, steps = work["group_steps"], work["steps"]
    fit_group = fit["workload"]["group_steps"]
    original = group == fit_group
    expected = fit["workload"] | {"group_steps": group, "groups": work["groups"]}
    if work != expected or any(
        metrics[k] != fit[k]
        for k in ("program_sha256", "record_sha256", "deterministic_ops_requested")
    ):
        raise ValueError("different trace inputs, program or XLA settings")
    points = checkpoints(metrics)
    if not original and (group != 1 or "matched_pairs" in metrics):
        raise ValueError("expected an untimed single-step comparison")
    reference = {} if original else {p["step"]: p for p in fit["checkpoints"]}
    has_probe = any("next_batch" in p for p in points)
    for i, point in enumerate(points, 1):
        step, loss, weights = point["step"], point["losses"], point["weights"]
        if type(step) is not int or step != i * group:
            raise ValueError("unordered trajectory")
        check_error(loss, 0, group)
        if loss["max_step"] != step - group + loss["max_index"] + 1:
            raise ValueError("inconsistent global loss index")
        key = {
            "label": label,
            "steps": steps,
            "group_steps": group,
            "fit_group_steps": fit_group,
            "step": step,
        }
        other = reference.get(step, {})
        row = key | {
            "deterministic_ops_requested": metrics["deterministic_ops_requested"],
            "matched_pairs": pairs if original else None,
            "same_weights": weights == other["weights"] if other else None,
            "weight_layer": peak_layer(work, weights),
        }
        for prefix, error in (("loss", loss), ("weight", weights)):
            row.update({f"{prefix}_{k}": error.get(k) for k in ERROR})
        row.update(loss_max_step=loss["max_step"], loss_last_abs=loss["last_abs"])
        if step == steps:
            row.update(endpoints(metrics, fit))
        if ("next_batch" in point) != (has_probe and step < steps):
            raise ValueError("incomplete or extra next-batch probe")
        gate = None
        if "next_batch" in point:
            data = point["next_batch"]
            gate = key | probe(work, step, data)
            gate["same_probe"] = (
                data == other["next_batch"] if "next_batch" in other else None
            )
        yield row, gate


def endpoints(metrics, fit):
    # Keep the actual digests even if changing group size changes the fit.
    row = {k: metrics[k] for k in ("program_sha256", "record_sha256")}
    single = {}
    for name in ("rust", "jax"):
        saved = metrics["f32_sha256"][name]
        if metrics["workload"]["group_steps"] == 1:
            values = [p["losses"][f"{name}_at_max"] for p in metrics["checkpoints"]]
            single[name] = {"f32_sha256": saved, "losses": values}
            check.verify_digests(single[name])
        for k in ("losses", "final"):
            row[f"{name}_{k}_sha256"] = saved[k]
            row[f"same_{name}_{k}"] = saved[k] == fit["f32_sha256"][name][k]
    if single:
        verify_losses(metrics["checkpoints"], 1, single)
    return row


def reports(entries):
    for label, source in entries:
        path = Path(source)
        if path.is_file() or (path / "run.json").is_file():
            yield label, trace.timed_report(path)
        else:
            files = sorted(path.glob("*.json"))
            if not files:
                raise ValueError(f"missing timed fits in {path}")
            for file in files:
                yield label, trace.timed_report(file)


def tables(args):
    index = {}
    with args.index.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = row["label"], int(row["steps"]), int(row["group_steps"])
            if key in index:
                raise ValueError("duplicate timing index")
            index[key] = row
    cases = defaultdict(dict)
    for label, _, metrics in export.sources(args.traces):
        work = metrics["workload"]
        check._workload(work | {"trainer": "Student"}, "Student")
        if type(metrics["deterministic_ops_requested"]) is not bool:
            raise ValueError("invalid XLA mode")
        case = cases[label, work["steps"]]
        group = work["group_steps"]
        if group in case:
            raise ValueError("duplicate trace")
        case[group] = metrics

    rows, gates = [], []
    for label, timed in reports(args.pairs):
        if not timed["pairs"]:
            raise ValueError("empty timed comparison")
        arm = timed["pairs"][0]["arms"]["rust"]
        steps, group = arm["steps"], arm["group_steps"]
        case = cases.pop((label, steps), {})
        if group not in case or (label, steps, group) not in index:
            raise ValueError("missing corresponding trace or timing index")
        fit = case[group]
        count = verify_timed(fit, timed, index[label, steps, group])
        for metrics in case.values():
            for row, gate in trajectory(label, metrics, fit, count):
                rows.append(row)
                if gate is not None:
                    gates.append(gate)
    if cases:
        raise ValueError("trace without timed report")

    def order(row):
        return row["label"], row["steps"], -row["group_steps"], row["step"]

    return {"trajectory": sorted(rows, key=order), "gates": sorted(gates, key=order)}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("--traces", "--pairs"):
        cli.add_argument(
            flag, action="append", nargs=2, metavar=("LABEL", "PATH"), required=True
        )
    cli.add_argument("--index", type=Path, default=HERE / "pairs.csv")
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args(argv)
    for name, rows in tables(args).items():
        out = io.StringIO()
        if rows:
            fields = dict.fromkeys(k for row in rows for k in row)
            writer = csv.DictWriter(out, fieldnames=list(fields), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        path = args.out / f"{name}.csv"
        payload = out.getvalue().encode()
        if args.write:
            path.write_bytes(payload)
        elif path.read_bytes() != payload:
            cli.error(f"stale {path.name}")


if __name__ == "__main__":
    main()
