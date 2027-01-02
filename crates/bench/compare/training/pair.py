"""Alternate Rust and JAX CPU or GPU refits on the same recorded batches.

Pass shared refit options after --. Each file supplies its number of warm
runs. Compare a fresh Rust process with JAX in this process. The first
fit in each block is excluded from the latency statistics.

For a comparison between recipes, put the shared options first, then
--rust-only and/or --jax-only followed by their respective options.
Choose each setting in one place per trainer. An unequal objective can
change the loss even on the first batch. Grade decisions separately.

Use --longer-record once per input to give Rust additional steps on the
same examples. The tool checks that both trainers see identical batches
and symmetry assignments up to the end of the shorter run. This measures
two training budgets and must be reported separately from equal work.
"""

import argparse
import json
import math
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import replay
import training_objective


@dataclass(frozen=True)
class Fit:
    times: list[float]
    first_loss: float
    recent_loss: float
    spread: float
    curve: list[float] | None = None

    def __post_init__(self):
        if len(self.times) < 2 or any(
            not math.isfinite(t) or t <= 0 for t in self.times
        ):
            raise ValueError("expected positive cold and warm timings")
        if (
            not all(
                map(math.isfinite, [self.first_loss, self.recent_loss, self.spread])
            )
            or self.spread < 0
        ):
            raise ValueError("invalid loss or repeat spread")

        if self.curve is not None and (
            not isinstance(self.curve, list)
            or not self.curve
            or not all(type(x) in (int, float) and math.isfinite(x) for x in self.curve)
            or self.curve[0] != self.first_loss
        ):
            raise ValueError("invalid loss curve")

    def latency(self):
        samples = sorted(self.times[1:])
        return statistics.median(samples), samples[(95 * len(samples) - 1) // 100]


def read_fit(output, *, cpu=False):
    # Require numbered trials in their original order, including cold
    # trial zero. Never substitute a host timing for a missing device
    # timing. A CPU measurement requires the packed CPU trainer.
    trial, ms = ("trial", "ms") if cpu else ("device_trial", "device_ms")
    times = []
    fields = {}
    curve = None
    for line in output.splitlines():
        tokens = dict(x.split("=", 1) for x in line.split() if "=" in x)
        if "loss_curve" in tokens:
            if curve is not None:
                raise ValueError("duplicate loss curve")
            curve = json.loads(tokens["loss_curve"])
            if not isinstance(curve, list):
                raise ValueError("expected a loss curve array")
        for key in ("repeat_weights_max_spread", "first_loss", "recent_loss"):
            if key in tokens:
                if key in fields:
                    raise ValueError(f"duplicate {key}")
                fields[key] = float(tokens[key])
        if cpu and ("device_trial" in tokens or "device_ms" in tokens):
            raise ValueError("expected CPU timings")
        if trial in tokens or ms in tokens:
            if cpu and not line.startswith("Winograd "):
                raise ValueError("expected packed CPU trainer")
            if tokens.get(trial) != str(len(times)) or ms not in tokens:
                raise ValueError("incomplete or reordered timing")
            times.append(float(tokens[ms]))
    if len(fields) != 3:
        raise ValueError("missing Rust loss or spread")
    return Fit(
        times,
        fields["first_loss"],
        fields["recent_loss"],
        fields["repeat_weights_max_spread"],
        curve,
    )


def rust(config):
    command = replay.rust_command(config)
    if getattr(config, "loss_curve", False):
        command.append("--loss-curve")
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise SystemExit(result.stderr or f"runner exited {result.returncode}")
    replay.parse_weights(result.stdout)
    fit = read_fit(result.stderr, cpu=config.math is None)
    if config.export:
        if fit.spread != 0:
            raise ValueError("one checkpoint cannot represent differing Rust fits")
        with config.export.open("x") as stream:
            stream.write(result.stdout)
    return fit


def compare(path, native, reference, repeat):
    if len(native.times) != repeat + 1 or len(reference.times) != repeat + 1:
        raise ValueError(f"{path} expected {repeat} warm fits per implementation")
    rm, rp = native.latency()
    jm, jp = reference.latency()
    first = abs(native.first_loss - reference.first_loss)
    print(
        f"pair={path} warm={repeat} rust_ms={rm:.6f} jax_ms={jm:.6f} "
        f"rust_p95={rp:.6f} jax_p95={jp:.6f} first_loss_gap={first:.8g} "
        f"rust_recent={native.recent_loss:.9g} jax_recent={reference.recent_loss:.9g} "
        f"rust_spread={native.spread:.8g} jax_spread={reference.spread:.8g}",
        flush=True,
    )
    return rm <= jm, rp <= jp


def loss_curve(path, native, reference, steps):
    left, right = native.curve, reference.curve
    if left is None or right is None or len(left) != steps or len(right) != steps:
        raise ValueError(f"{path} expected {steps} losses per fit")
    gaps = [abs(x - y) for x, y in zip(left, right, strict=True)]
    return {
        "record": str(path),
        "updates": steps,
        "max_gap": max(gaps),
        "peak_update": gaps.index(max(gaps)) + 1,
        "rust": left,
        "jax": right,
    }


def extension(reference, candidate):
    """Validate training inputs, excluding learned outputs, timers and backend."""
    import numpy as np
    from training_views import orientations

    for key in (
        "width",
        "blocks",
        "positions",
        "holdout",
        "features",
        "source",
        "value_features",
        "value_labels",
        "epsilon",
        "rate",
    ):
        if reference[key] != candidate[key]:
            raise ValueError(f"longer run changes {key}")
    for key in (
        "value_positions",
        "augmentation",
        "value_order",
        "init_seed",
        "shuffle_seed",
    ):
        if (key in reference) != (key in candidate) or reference.get(
            key
        ) != candidate.get(key):
            raise ValueError(f"longer run changes {key}")
    weights = [
        np.asarray(row["weights"], dtype=np.float32) for row in (reference, candidate)
    ]
    if (
        weights[0].ndim != 1
        or not weights[0].size
        or not np.isfinite(weights[0]).all()
        or not np.array_equal(weights[0].view(np.uint32), weights[1].view(np.uint32))
    ):
        raise ValueError("longer run must start from the same finite weights")
    short, long = (len(data["losses"]) for data in (reference, candidate))
    if not 0 < short < long:
        raise ValueError("expected more updates in the longer record")
    for key in ("policy_batches", "value_batches"):
        left, right = reference[key], candidate[key]
        if len(left) != short or len(right) != long or left != right[:short]:
            raise ValueError(f"longer run changes the {key} prefix")
        # Balanced assignments can depend on future batches. Reconstruct
        # both complete plans before comparing their common steps.
        if mode := reference.get("augmentation"):
            a, b = (orientations(mode, np.asarray(rows)) for rows in (left, right))
            if not np.array_equal(a, b[: a.size]):
                raise ValueError(f"longer run changes {key} orientations")
    return short, long


def recipes(parser, tokens):
    """Split refit options without allowing overrides of the benchmark itself."""
    permitted = {
        "--warmup",
        "--peak-rate",
        "--average",
        "--cosine",
        "--policy-decay",
        *("--" + key.replace("_", "-") for key in training_objective.KEYS),
    }
    sections = {"shared": []}
    current = "shared"
    for token in tokens:
        if token in ("--rust-only", "--jax-only"):
            if token in sections:
                parser.error(f"repeated {token} section")
            current = token
            sections[current] = []
        else:
            sections[current].append(token)
    for name, flags in sections.items():
        if name != "shared" and not flags:
            parser.error(f"empty {name} section")
        if flags and not flags[0].startswith("--"):
            parser.error(f"expected a refit option at the start of {name}")

    def settings(name):
        flags = sections["shared"] + sections.get(name, [])
        seen = set()
        for token in flags:
            if not token.startswith("--"):
                continue
            key = token.partition("=")[0]
            if key not in permitted:
                parser.error(f"expected an objective or schedule option, got {token}")
            if key in seen:
                parser.error(f"repeated setting {key} for {name}")
            seen.add(key)
        return flags

    return settings("--rust-only"), settings("--jax-only")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument(
        "--loss-curve",
        action="store_true",
        help="print both loss sequences after timing on identical schedules",
    )
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--math", help="packed Rust GPU convolution math")
    backend.add_argument(
        "--cpu", action="store_true", help="time complete packed CPU fits"
    )
    parser.add_argument(
        "--dispatch",
        choices=("step", "scan"),
        help="JAX dispatch, defaults to step on CPU and scan on GPU",
    )
    parser.add_argument(
        "--indexed",
        action="store_true",
        help="include gathers and input conversion in JAX timings for a storage sensitivity run",
    )
    parser.add_argument(
        "--separate", action="store_true", help="separate JAX policy and value batches"
    )
    parser.add_argument(
        "--jax-first", action="store_true", help="start with JAX on the first record"
    )
    parser.add_argument(
        "--require-no-slower",
        action="store_true",
        help="require median and p95 at or below JAX per record",
    )
    parser.add_argument(
        "--save-quality",
        type=Path,
        help="create a directory with checkpoints and a Rust --paired-quality manifest",
    )
    parser.add_argument(
        "--quality-locality",
        action="append",
        nargs=3,
        metavar=("RADIUS", "NEAR", "FAR"),
        help="apply one grid adjustment to both groups during Rust grading only",
    )
    parser.add_argument(
        "--quality-symmetry",
        type=float,
        action="append",
        nargs=2,
        metavar=("BLEND", "GAIN"),
        help="apply the same square-grid value adjustment to both groups during grading",
    )
    parser.add_argument(
        "--positions",
        type=Path,
        help="grade all saved fits on these independent solved decisions",
    )
    parser.add_argument(
        "--longer-record",
        type=Path,
        action="append",
        help="longer Rust training record, repeat once per JAX record in matching order",
    )
    parser.add_argument("records", type=Path, nargs="+")
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    if args.loss_curve and args.longer_record:
        parser.error("--loss-curve requires equal training lengths")
    if args.longer_record and len(args.longer_record) != len(args.records):
        parser.error("supply exactly one --longer-record per input record")
    candidate_paths = args.longer_record or args.records
    destination = args.save_quality
    locality = None
    if args.quality_locality:
        if not destination:
            parser.error("--quality-locality requires --save-quality")
        if len(args.quality_locality) != 1:
            parser.error("supply --quality-locality only once")
        raw, near, far = args.quality_locality[0]
        try:
            radius = int(raw)
            gains = (float(near), float(far))
        except ValueError:
            parser.error("expected a grid radius and two gains")
        if not 0 <= radius <= sys.maxsize or not all(
            0 <= x <= float.fromhex("0x1.fffffep+127") for x in gains
        ):
            parser.error("invalid radius or nonnegative float32 gains")
        locality = [radius, *gains]
    symmetry = None
    if args.quality_symmetry:
        if not destination:
            parser.error("--quality-symmetry requires --save-quality")
        if len(args.quality_symmetry) != 1:
            parser.error("supply --quality-symmetry only once")
        blend, gain = args.quality_symmetry[0]
        if not 0 <= blend <= 1 or not 0 <= gain <= float.fromhex("0x1.fffffep+127"):
            parser.error("invalid symmetry blend or nonnegative float32 gain")
        symmetry = [blend, gain]
    if args.positions and (not destination or not args.positions.is_file()):
        parser.error("--positions needs --save-quality and a solved position file")
    if destination:
        if destination.exists() or destination.is_symlink():
            parser.error("--save-quality needs a new directory")
        if len({path.resolve() for path in args.records}) != len(args.records):
            parser.error("each saved fit needs a distinct record")
    candidate, baseline = recipes(parser, argv[split + 1 :])
    if args.loss_curve and candidate != baseline:
        parser.error("--loss-curve needs identical objectives and schedules")

    dispatch = args.dispatch or ("step" if args.cpu else "scan")
    # Validate both configurations before loading the JAX runtime.
    jobs = []
    for i, record in enumerate(args.records):
        native = replay.parse_args(
            [
                str(candidate_paths[i]),
                "--device",
                "rust",
                "--runner",
                str(args.runner),
                "--backend",
                "packed",
                *([] if args.cpu else ["--math", args.math]),
                *(
                    ["--export", str(destination / f"native-{i}.json")]
                    if destination
                    else []
                ),
                *candidate,
            ]
        )
        reference = replay.parse_args(
            [
                str(record),
                "--device",
                "cpu" if args.cpu else "gpu",
                "--time-host" if args.cpu else "--time-loss",
                *([] if args.indexed else ["--prebatch"]),
                *(["--stepwise"] if dispatch == "step" else []),
                "--precision",
                "highest",
                *([] if args.separate else ["--combine"]),
                *(
                    ["--export-warm", str(destination / f"reference-{i}")]
                    if destination
                    else []
                ),
                *baseline,
            ]
        )
        native.loss_curve = reference.loss_curve = args.loss_curve
        jobs.append((record, native, reference))

    import replay_jax

    # Keep at most one pair resident and fail before timing or exporting
    # any checkpoint if a later record changes its inputs.
    sizes = []
    if args.longer_record:
        for path, longer in zip(args.records, candidate_paths, strict=True):
            try:
                sizes.append(extension(replay_jax.load(path), replay_jax.load(longer)))
            except ValueError as error:
                parser.error(f"{path} and {longer}: {error}")
    if candidate != baseline:
        print("recipes=" + json.dumps({"rust": candidate, "jax": baseline}), flush=True)
    panels = []
    if destination:
        destination.mkdir()
    medians = tails = both = 0
    for i, (path, native, reference) in enumerate(jobs):
        data = replay_jax.load(path)
        repeat = len(data["ms"]) - 1
        updates = len(data["losses"]) if args.loss_curve else None
        del data
        if repeat < 1:
            parser.error(f"missing warm trials in {path}")
        native.repeat = repeat
        if sizes:
            short, long = sizes[i]
            print(
                f"longer_record={candidate_paths[i]} rust_steps={long} jax_steps={short}",
                flush=True,
            )
        first = (i % 2 == 1) ^ args.jax_first
        print(
            f"record={path} math={args.math or 'cpu'} dispatch={dispatch} first={'jax' if first else 'rust'}",
            flush=True,
        )
        if first:
            j = Fit(**replay_jax.run(reference))
            r = rust(native)
        else:
            r = rust(native)
            j = Fit(**replay_jax.run(reference))
        median, tail = compare(path, r, j, repeat)
        if args.loss_curve:
            report = loss_curve(path, r, j, updates)
            print("loss_curve=" + json.dumps(report, allow_nan=False), flush=True)
        medians += median
        tails += tail
        both += median and tail
        if destination:
            warm = sorted(reference.export_warm.glob("*.json"))
            if not native.export.is_file() or len(warm) != repeat:
                raise ValueError("incomplete checkpoint export")
            panels.append(
                {
                    "record": str(path.resolve()),
                    "candidate": [native.export.name],
                    "reference": [str(p.relative_to(destination)) for p in warm],
                    "positions": str(args.positions.resolve())
                    if args.positions
                    else None,
                }
            )
    if destination:
        manifest = destination / "panels.json"
        with manifest.open("x") as stream:
            study = {"budgets": [8, 32, 128], "panels": panels}
            if locality is not None:
                study["policy_locality"] = locality
            if symmetry is not None:
                study["value_symmetry"] = symmetry
            json.dump(study, stream, indent=2)
            stream.write("\n")
        print(f"quality_manifest={manifest}")
    print(
        f"records={len(jobs)} median_no_slower={medians} p95_no_slower={tails} both_no_slower={both}"
    )
    if args.require_no_slower and both != len(jobs):
        parser.error("warm timing exceeded the reference")


if __name__ == "__main__":
    main()
