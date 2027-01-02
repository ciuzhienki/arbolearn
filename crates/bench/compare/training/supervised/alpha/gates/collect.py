"""Replay the CPU plan outside the timing study, one case at a time."""

import argparse
import os
import resource
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "quality/gates"))

import backward
import residual
from probe import call, configure_jax, jax, panel, peer, process
from verify import POINTS, cases, inputs, line, require, sha, source


def integer_checks(binary, report, device):
    """Hold Rust fixed and supply JAX with precomputed Adam bias corrections."""
    spec = report["spec"]
    trial = report["trials"][0]
    with process([binary, "--cpu-plan"]) as worker:
        data = call(worker, spec)
        fixture, arrays = panel.rust_header(data, spec, "cpu", cpu_plan=True)
        require(fixture == trial["fixture"], "changed fixture")
        run = peer.build(spec, arrays, True, device)
        checks = {}
        for key in POINTS:
            n = int(key)
            rust = call(worker, [n, 1, True])
            checks[key] = panel.verify(
                {"rust": rust, "jax": run(n, 1, True)},
                arrays[0],
                arrays[-1],
                spec["objective"],
                n,
                1,
                trial["reference_loss"],
            )
            require(checks[key]["rust"] == trial["checks"][key]["rust"], "Rust drift")
    return checks


def emit(record):
    sys.stdout.buffer.write(line(record))
    sys.stdout.flush()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    args = cli.parse_args()
    require(len(os.sched_getaffinity(0)) == 1, "bind to one CPU")
    configure_jax(jax, cpu_async=False)
    (device,) = jax.devices()
    require(device.platform == "cpu" and not jax.config.jax_enable_x64, "need CPU f32")
    binary = args.program.resolve(strict=True)
    digest = sha(binary.read_bytes())
    files = inputs()
    emit({"worker": digest, "jax": jax.__version__, "inputs": files})
    for report in cases():
        trial = report["trials"][0]
        require(trial["jax"]["jax"] == jax.__version__, "different JAX version")
        for integer in (False, True):
            checks = (
                integer_checks(binary, report, device) if integer else trial["checks"]
            )
            original = source(report, checks, integer)
            print(original["case"], original["seed"], file=sys.stderr, flush=True)
            probe = backward.measure(binary, original, device)
            if "invalid_observer" in probe:
                emit(probe)
                raise ValueError(probe["invalid_observer"])
            full = residual.diagnose(binary, device, original, probe)
            record = {"probe": probe, "full": full}
            if integer:
                record["checks"] = checks
            emit(record)
            jax.clear_caches()
            peak = sum(
                resource.getrusage(w).ru_maxrss
                for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
            )
            print("Peak KiB", peak, file=sys.stderr, flush=True)
            require(peak < 2**21, "stop at two GiB")
    require(files == inputs() and digest == sha(binary.read_bytes()), "inputs changed")


if __name__ == "__main__":
    main()
