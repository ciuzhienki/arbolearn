"""Reconstruct the fused outputs, block layout, and paired timing comparisons."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

import joint
import shared
from joint import HERE, Joint, quadrature, require, sources

# isort: split
from device.review import check_trace, encode, read_tensors, sensors
from packets import OUTPUT, STRIDE


def audit(inputs, folder, collector=joint):
    meta = json.loads((folder / "session.json").read_bytes())
    quad = quadrature(True)
    require(
        meta["quad"] == sha256(quad).hexdigest() and meta["sources"] == sources(),
        "device inputs",
    )
    require(meta["device"]["source"] == sha256(collector.code()).hexdigest(), "kernel")
    tensors = read_tensors(folder / "outputs.bin", meta["sizes"])
    used = set()
    traces = []
    errors = [
        [
            "batch",
            "resident",
            "fallback",
            "bytes",
            "target",
            "backup",
            "mass",
            "logit_step",
            "scalar_step",
            "original_outside",
            "joint_outside",
        ]
    ]
    timing = [
        ["page", "roots", "warp_us", "joint_us", "median_ratio", "max_ratio", "pass"]
    ]
    for (name, rows, index), saved in zip(
        collector.groups(inputs), meta["jobs"], strict=True
    ):
        job = Joint(name, rows, {}, index)
        batch = job.batch
        require(saved["inputs"] == batch.describe() and name == saved["name"], "packet")
        require(
            saved["bytes"] == 8 * ((STRIDE + OUTPUT) * batch.count + len(quad)),
            "resident bytes",
        )
        answers = saved["answers"]
        want = {"joint_step", "joint_target"}
        if index is not None:
            want.add("warp_step")
        require(set(answers) == want, "output names")
        gaps = {}
        for key, digest in answers.items():
            out = tensors[digest]
            mode, path = key.split("_")
            gaps[key] = job.check(mode, path, out)
            used.add(digest)
        before = sum(abs(ref[0][-1]) > 1 for ref in job.truth)
        after = sum(
            abs(y[-1]) > 1
            for y in batch.unpack(tensors[answers["joint_target"]], False)
        )
        errors.append(
            [
                name,
                batch.count,
                len(batch.host),
                saved["bytes"],
                *gaps["joint_target"],
                *gaps["joint_step"][:2],
                before,
                after,
            ]
        )
        values = iter(saved["times"])
        pairs = []
        for order in job.orders():
            times = {}
            for expected in order:
                method, trace = next(values)
                require(method == expected, "timing order")
                check_trace(trace, answers[method + "_step"])
                require(
                    not traces or trace["start_ns"] > traces[-1],
                    "overlapping measurements",
                )
                traces.extend([trace["start_ns"], trace["end_ns"]])
                times[method] = median(trace["wall_ns"]) / 1e3
            pairs.append(
                (times["warp"], times["joint"], times["joint"] / times["warp"])
            )
        require(next(values, None) is None, "extra timing")
        if index is not None:
            warp, joint, ratios = zip(*pairs, strict=True)
            timing.append(
                [
                    index,
                    batch.count,
                    median(warp),
                    median(joint),
                    median(ratios),
                    max(ratios),
                    int(median(ratios) <= 1.5),
                ]
            )
    require(used == tensors.keys(), "output coverage")
    sensor = sensors(folder / "sensors.csv", traces)
    print("sensor", sensor, "clock setup", meta["device_ns"])
    return {"agreement": encode(errors), "latency": encode(timing)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--shared", action="store_true")
    args = cli.parse_args()
    if args.output:
        args.output.mkdir(parents=True)
    collector = shared if args.shared else joint
    for key, content in audit(args.inputs, args.records, collector).items():
        path = (args.output or HERE / ("shared" if args.shared else "device")) / (
            key + ".tsv"
        )
        if args.output:
            path.write_bytes(content)
        else:
            require(path.read_bytes() == content, key)
