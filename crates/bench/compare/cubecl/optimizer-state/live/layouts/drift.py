"""Attribute a rejected scratch experiment using full f32 losses and snapshots."""

import argparse
import json
import os
import re
from pathlib import Path

from report import live, quality, require


def extract(data, slot):
    return {name: data[name][slot] for name in live.KEYS} | {
        "losses": [pair[slot] for pair in data["losses"]]
    }


def drift(anchor, alternate):
    """Compare the same Rust paths under two workspace settings."""
    import numpy as np

    case = live.design(anchor["task"])

    # Prefix inputs, rates, target clocks, replay and initialization must match.
    def metadata(row):
        return {k: v for k, v in row.items() if k not in ("losses", *live.KEYS)}

    require(metadata(anchor) == metadata(alternate), "different work")
    for key in ("prefix_online", "prefix_target"):
        require(anchor[key] == alternate[key], "prefix changed before the graph")
    results = {}
    for i, mode in enumerate(("gradient", "live")):
        other = extract(alternate, i)
        diff = live.compare(anchor, other)[mode]
        left = np.asarray(anchor["losses"], "<f4")[:, i]
        right = np.asarray(other["losses"], "<f4")
        hits = np.flatnonzero(left.view("<u4") != right.view("<u4"))
        results[mode] = diff | {
            "first_bit_change": int(hits[0]) + 1 if hits.size else None,
            "bit_changes": int(hits.size),
        }
    baseline = extract(alternate, 0)
    live_candidate = extract(alternate, 1)
    losses = np.asarray(alternate["losses"], np.float64)
    require(len(losses) == case["next_step"], "wrong step count")
    error = abs(losses[:, 1] - losses[:, 0])
    # Match timing.rs. Exclude the two prefix and one continuation update.
    scaled = error / (1 + abs(losses[:, 0]))
    summary = {
        "max_abs_loss": float(max(error[2:-1])),
        "max_scaled_loss": float(max(scaled[2:-1])),
        "next_loss": float(error[-1]),
    }
    for key in ("online", "target", "next_online", "next_target"):
        summary[key] = float(max(abs(np.subtract(baseline[key], live_candidate[key]))))
    summary["close"] = (
        summary["max_scaled_loss"] <= 2e-5
        and scaled[-1] <= 2e-5
        and max(summary[k] for k in ("online", "target", "next_online", "next_target"))
        <= 2e-5
    )
    summary["close"] = bool(summary["close"])
    return {"vs_anchor": results, "inside_candidate": summary}


def check(folder, task, anchor, program):
    os.environ["JAX_PLATFORMS"] = "cpu"
    case = live.design(task)
    source = folder / f"{task}.json"
    original = live.read_values(anchor, case)
    alternative = live.read_values(source, case)
    output = drift(original, alternative)
    output["sha256"] = [live.digest(f.read_bytes()) for f in (anchor, source)]
    log = (folder / f"difference-{task}.log").read_text()
    require(
        re.findall("loss at step ([0-9]+)", log)
        == [str(output["vs_anchor"]["live"]["first_bit_change"])],
        "first solo mismatch disagrees",
    )
    runs = [{"weights": extract(alternative, index)} for index in (0, 1)]
    quality(program, case, original, runs)
    for name, row in zip(("gradient", "live"), runs, strict=True):
        scores = row["policy"]
        for entry in scores.values():
            entry["anchor_live"] = entry.pop("rust")
            entry["candidate"] = entry.pop("jax")
        output["vs_anchor"][name]["policy_vs_anchor_live"] = scores
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("anchors", type=Path)
    cli.add_argument("program", type=Path)
    args = cli.parse_args()
    results = {
        task: check(
            args.folder, task, args.anchors / f"separate-{task}.json", args.program
        )
        for task in live.CASES
    }
    print(json.dumps(results, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
