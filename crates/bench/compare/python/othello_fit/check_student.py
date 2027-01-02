"""Compare one Rust Student fit and one JAX fit without importing either backend.

Before saving each fit, the runner adds record_sha256 over the exact bytes of
its input archive. Only solver labels from that archive are supported. This
check measures numerical drift and does not choose an acceptance threshold.
"""

import argparse
import hashlib
import json
import math
import re
import shlex
import sys
from array import array
from pathlib import Path

_SIZES = ("width", "batch", "steps", "group_steps", "groups")
_WORKLOAD = (*_SIZES, "blocks", "separate_values", "augmentation", "rate", "epsilon")
_MATCH = (*_WORKLOAD, "record_sha256", "repeats", "loss_reads", "warmup_ms")
_POSITIVE = (
    "repeats",
    "loss_reads",
    "shared_setup_ns",
    "setup_ns",
    "first_fit_ns",
    "start_unix_ns",
    "end_unix_ns",
)
_COUNTS = ("load_ns", "capture_ns", "warmup_ms", "warmup_ns", "warmups")
_FIELDS = {
    *_MATCH,
    *_POSITIVE,
    *_COUNTS,
    "trainer",
    "times_ns",
    "first_step_loss",
    "repeat_loss_max_spread",
    "first",
    "final",
    "losses",
}
_AUGMENTATIONS = (None, "d4", "d4-cycle", "d4-balanced", "d4-alternate")
# Halfway points where rounding to f32 yields zero or infinity.
_MIN = float.fromhex("0x1p-150")
_MAX = float.fromhex("0x1.ffffffp127")


def binary_id(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def deterministic_ops_requested(env):
    """Record one explicit request only. Never archive arbitrary XLA flags."""
    raw = env.get("XLA_FLAGS", "").strip()
    if raw and not raw.startswith("-"):
        raise ValueError("cannot audit file-based XLA_FLAGS")
    key = "--xla_gpu_deterministic_ops"
    flags = [x for x in shlex.split(raw) if key[2:] in x.partition("=")[0]]
    if not flags or flags == [key + "=false"]:
        return False
    if flags == [key + "=true"]:
        return True
    raise ValueError("expected at most one explicit deterministic_ops=true or false")


def _sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _number(x):
    return type(x) in (int, float) and (x == 0 or _MIN < abs(x) < _MAX)


def _counts(row, positive, nonnegative):
    for field in (*positive, *nonnegative):
        n = row[field]
        minimum = 1 if field in positive else 0
        if type(n) is not int or not minimum <= n < 2**64:
            raise ValueError(f"invalid {field}")


def _timings(row):
    _counts(row, _POSITIVE, _COUNTS)
    captured = row["capture_ns"] > 0
    if row["setup_ns"] != row["shared_setup_ns"] + row["capture_ns"] or captured != (
        row["trainer"] == "Student"
    ):
        raise ValueError("inconsistent student setup or capture")
    if (
        bool(row["warmup_ms"]) != bool(row["warmups"])
        or bool(row["warmups"]) != bool(row["warmup_ns"])
        or row["warmup_ns"] < row["warmup_ms"] * 1_000_000
    ):
        raise ValueError("inconsistent student warmup")
    times = row["times_ns"]
    if (
        not isinstance(times, list)
        or len(times) != row["repeats"]
        or any(type(t) is not int or t <= 0 for t in times)
        or sum(times) > row["end_unix_ns"] - row["start_unix_ns"]
    ):
        raise ValueError("invalid student times or clock window")


def validate(row, trainer):
    """Return the fields which must match across independently timed arms."""
    if not isinstance(row, dict) or row.keys() != _FIELDS:
        fields = _FIELDS ^ row.keys() if isinstance(row, dict) else _FIELDS
        raise ValueError(f"missing or unsupported student fields {fields}")
    fields = metadata(row, trainer)
    n = _parameter_count(row)
    for field, size in (("first", n), ("final", n), ("losses", row["steps"])):
        _vector(row, field, size)
    loss = row["first_step_loss"]
    if (
        not _number(loss)
        or loss < 0
        or min(row["losses"]) < 0
        or abs(loss - row["losses"][0]) > 2e-5 * (1 + abs(loss))
    ):
        raise ValueError("invalid student loss or independent first update")
    return fields


def metadata(row, trainer):
    """Identify a timed workload, including optimizer and group boundaries."""
    if not isinstance(row, dict) or not _FIELDS.difference(("first", "final")).issubset(
        row
    ):
        raise ValueError("missing student comparison metadata")
    if not _sha256(row["record_sha256"]):
        raise ValueError("invalid record_sha256")
    spread = row["repeat_loss_max_spread"]
    if not _number(spread) or spread < 0:
        raise ValueError("invalid student loss spread")
    _timings(row)
    if row["loss_reads"] != 1:
        raise ValueError("invalid student loss reads")
    _workload(row, trainer)
    return {field: row[field] for field in _MATCH}


def _workload(row, trainer):
    if trainer not in ("Student", "JAX") or row["trainer"] != trainer:
        raise ValueError("unexpected student trainer")
    _counts(row, _SIZES, ("blocks",))
    if (
        row["batch"] != 32
        or row["group_steps"] * row["groups"] != row["steps"]
        or row["steps"] >= 2**31
        or type(row["separate_values"]) is not bool
        or row["augmentation"] not in _AUGMENTATIONS
        or row["rate"] != 0.001
        or row["epsilon"] != 1e-5
    ):
        raise ValueError("invalid student batches, schedule or Adam controls")
    return {field: row[field] for field in _WORKLOAD}


def _parameter_count(row):
    w = row["width"]
    n = 9 * w * (2 + 2 * row["blocks"] * w) + 64 * w * 66
    if n >= 2**31:
        raise ValueError("invalid residual dimensions")
    return n


def _vector(row, field, size):
    data = row[field]
    if not isinstance(data, list) or len(data) != size or not all(map(_number, data)):
        raise ValueError(f"expected {size} finite values in {field}")


def checkpoint(row, trainer, index):
    """Validate one untimed group with a one-based index."""
    fields = {*_WORKLOAD, "step", "trainer", "losses", "weights"}
    if not isinstance(row, dict) or row.keys() != fields:
        raise ValueError("invalid student checkpoint fields")
    work = _workload(row, trainer)
    step = row["step"]
    n = row["group_steps"]
    if type(step) is not int or not (1 <= index <= row["groups"]) or step != n * index:
        raise ValueError("inconsistent student checkpoint sequence")
    _vector(row, "weights", _parameter_count(row))
    _vector(row, "losses", n)
    if min(row["losses"]) < 0:
        raise ValueError("negative checkpoint loss")
    return work


def _error(rust, jax, start, stop):
    # Keep global indices in the flat Burn layout. Resolve ties by first
    # occurrence. The symmetric L2 denominator is local to this interval.
    indices = range(start, stop)
    peak = max(indices, key=lambda i: abs(rust[i] - jax[i]))
    squares = math.fsum((rust[i] - jax[i]) ** 2 for i in indices)
    scale = max(math.fsum(x[i] ** 2 for i in indices) for x in (rust, jax))
    return {
        "count": len(indices),
        "max_index": peak,
        "max_abs": abs(rust[peak] - jax[peak]),
        "rust_at_max": rust[peak],
        "jax_at_max": jax[peak],
        "rmse": math.sqrt(squares / len(indices)),
        "relative_l2": math.sqrt(squares / scale) if scale else 0.0,
    }


def _layers(width, blocks):
    # The input planes are mover and opponent. Both heads flatten the
    # full 8 by 8 feature map. The last policy slot is the pass.
    yield "stem", 9 * width * 2
    for i in range(blocks):
        yield f"blocks.{i}.first", 9 * width * width
        yield f"blocks.{i}.second", 9 * width * width
    yield "policy", 64 * width * 65
    yield "value", 64 * width


def compare(rust, jax):
    """Compare all coefficients and pre-update losses from decoded JSON.

    max_index is zero-based in the full vector. max_step is one-based.
    relative_l2 divides the difference norm by the larger of the two norms,
    with zero error for two all-zero vectors.
    """
    metadata = validate(rust, "Student")
    other = validate(jax, "JAX")
    for key in metadata:
        if metadata[key] != other[key]:
            raise ValueError(f"student fits disagree on {key}")
    n = len(rust["first"])
    result = {"record_sha256": metadata["record_sha256"], "parameters": n}
    for phase in ("first", "final"):
        x, y = rust[phase], jax[phase]
        result[phase] = weights_error(metadata, x, y)
    result["first_step_loss"] = _error(
        [rust["first_step_loss"]], [jax["first_step_loss"]], 0, 1
    )
    result["losses"] = loss_error(rust["losses"], jax["losses"], 0)
    return result


def weights_error(work, rust, jax):
    """Compare two validated parameter vectors, retaining global indices."""
    layers = {}
    start = 0
    for name, size in _layers(work["width"], work["blocks"]):
        layers[name] = _error(rust, jax, start, start + size)
        start += size
    return _error(rust, jax, 0, start) | {"layers": layers}


def f32_digest(values):
    """SHA-256 of dense little-endian IEEE f32 values in archive order."""
    data = array("f", values)
    if data.itemsize != 4:
        raise ValueError("expected four-byte C floats")
    if sys.byteorder != "little":
        data.byteswap()
    return hashlib.sha256(data).hexdigest()


def verify_digests(arm):
    """Compact reports retain losses but omit the final parameter array."""
    saved = arm.get("f32_sha256")
    if "steps" in arm:
        _vector(arm, "losses", arm["steps"])
    if not isinstance(saved, dict) or saved.get("losses") != f32_digest(arm["losses"]):
        raise ValueError("inconsistent loss digest")
    if not _sha256(saved.get("final")):
        raise ValueError("invalid final digest")


def loss_error(rust, jax, offset):
    """Compare a contiguous validated run of losses at a zero-based offset."""
    losses = _error(rust, jax, 0, len(rust))
    losses["max_step"] = offset + losses["max_index"] + 1
    losses["last_abs"] = abs(rust[-1] - jax[-1])
    return losses


def _unique(fields):
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("duplicate student field")
    return result


def compare_files(rust_path, jax_path):
    """Read complete reports. Reject duplicate fields before validation."""

    def read(path):
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream, object_pairs_hook=_unique)

    return compare(read(rust_path), read(jax_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rust")
    parser.add_argument("jax")
    args = parser.parse_args()
    print(json.dumps(compare_files(args.rust, args.jax), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
