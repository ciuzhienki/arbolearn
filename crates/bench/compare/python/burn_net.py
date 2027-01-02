"""Check exported Burn weights and predictions with JAX or the NumPy reference."""

import argparse
import json
import math
import statistics
import time
from contextlib import nullcontext
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

SLOTS = 65
BOARD = 8
PLANES = 2
TOLERANCE = 2e-5


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _checked_int(value, minimum, name):
    if not _is_int(value) or value < minimum:
        raise ValueError(f"invalid {name}")
    return int(value)


def _contains_bool(values, ndim):
    if isinstance(values, np.ndarray):
        return values.dtype == bool
    if not isinstance(values, (list, tuple)):
        return isinstance(values, (bool, np.bool_))
    if ndim <= 1:
        return bool in map(type, values) or np.bool_ in map(type, values)
    return any(_contains_bool(item, ndim - 1) for item in values)


def _numeric(values, name, shape=None):
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf" or _contains_bool(values, raw.ndim):
        raise ValueError(f"invalid {name}")
    if shape is not None and raw.shape != shape:
        raise ValueError(f"invalid {name}")
    if not np.isfinite(raw).all():
        raise ValueError(f"non-finite {name}")
    return raw


def _float32_array(values, shape, name):
    raw = _numeric(values, name)
    if raw.shape not in ((math.prod(shape),), shape):
        raise ValueError(f"invalid {name}")
    with np.errstate(over="ignore"):
        out = np.asarray(raw, np.float32).reshape(shape)
    if not np.isfinite(out).all():
        raise ValueError(f"non-finite {name}")
    return out


def _validate_times(values):
    raw = _numeric(values, "times")
    if raw.ndim != 1:
        raise ValueError("invalid times")
    if raw.size < 2:
        raise ValueError("need cold and warm runs")
    times = np.asarray(raw, np.float64)
    if not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError("invalid times")
    return times.tolist()


def _load_jax():
    import jax
    import jax.numpy as jnp
    from jax import lax

    return jax, jnp, lax


def host_parameters(data):
    if not isinstance(data, dict):
        raise TypeError("invalid parameter buffer")
    width = _checked_int(data.get("width"), 1, "width")
    block_count = _checked_int(data.get("blocks"), 0, "blocks")
    hidden = BOARD * BOARD * width
    filters = 9 * width * (PLANES + 2 * block_count * width)
    expected_size = filters + hidden * (SLOTS + 1)
    flat = _float32_array(data.get("weights"), (expected_size,), "parameter buffer")
    offset = 0

    def take(*shape):
        nonlocal offset
        stop = offset + math.prod(shape)
        out = flat[offset:stop].reshape(shape)
        offset = stop
        return out

    def kernel(inputs):
        # Burn takes output, input, row, and column. JAX takes row, column, input, and output.
        return take(width, inputs, 3, 3).transpose(2, 3, 1, 0).copy()

    stem = kernel(PLANES)
    blocks = [(kernel(width), kernel(width)) for _ in range(block_count)]
    return stem, blocks, take(hidden, SLOTS), take(hidden, 1)


def parameters(data):
    jax, _, _ = _load_jax()
    return jax.device_put(host_parameters(data))


@cache
def _jax_forward():
    jax, jnp, lax = _load_jax()

    def conv(x, weight):
        return lax.conv_general_dilated(
            x, weight, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )

    @jax.jit
    def run(weights, features):
        # Return every logit. Mask moves on the host.
        stem, blocks, policy, value = weights
        x = jax.nn.relu(conv(features.astype(jnp.float32), stem))
        for first, second in blocks:
            x = jax.nn.relu(x + 0.5 * conv(jax.nn.relu(conv(x, first)), second))
        hidden = x.reshape(x.shape[0], -1)
        logits = hidden @ policy
        values = jnp.tanh((hidden @ value)[:, 0])
        return jnp.concatenate((logits, values[:, None]), axis=1)

    return run


def forward(weights, features):
    return _jax_forward()(weights, features)


def milliseconds(run):
    jax, _, _ = _load_jax()
    start = time.perf_counter()
    result = jax.device_get(run())
    return (time.perf_counter() - start) * 1000, result


def _host_arrays(weights):
    try:
        stem, blocks, policy, value = weights
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid weights") from exc
    if not isinstance(blocks, (list, tuple)):
        raise TypeError("invalid weights")
    stem = _numeric(stem, "weights")
    if stem.ndim != 4 or stem.shape[:3] != (3, 3, PLANES) or stem.shape[3] < 1:
        raise ValueError("invalid weights")
    width = stem.shape[3]

    def kernel(w):
        return _numeric(w, "weights", (3, 3, width, width))

    try:
        pairs = [(kernel(left), kernel(right)) for left, right in blocks]
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid weights") from exc
    hidden = BOARD * BOARD * width
    policy = _numeric(policy, "weights", (hidden, SLOTS))
    value = _numeric(value, "weights", (hidden, 1))
    return stem, pairs, policy, value


def reference(weights, x, reduced=(), rounding=True):
    """Double accumulation with optional rounding of each matrix input to ten fraction bits."""
    stem, blocks, policy, value = _host_arrays(weights)
    features = _numeric(x, "features")
    if features.shape[1:] != (BOARD, BOARD, PLANES) or not len(features):
        raise ValueError("invalid features")

    def cast(a, layer):
        if layer not in reduced:
            return a.astype(np.float64, copy=False)
        with np.errstate(over="ignore"):
            bits = a.astype(np.float32).view(np.uint32)
        if rounding:
            bits = bits + np.uint32(0x1000)
        return (bits & np.uint32(0xFFFFE000)).view(np.float32).astype(np.float64)

    def convolve(a, kernel, layer):
        padded = np.pad(cast(a, layer), ((0, 0), (1, 1), (1, 1), (0, 0)))
        patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        patches = patches.transpose(0, 1, 2, 4, 5, 3).reshape(len(a) * BOARD**2, -1)
        matrix = cast(kernel, layer).reshape(patches.shape[-1], -1)
        return (patches @ matrix).reshape(len(a), BOARD, BOARD, -1)

    h = np.maximum(0, convolve(features, stem, "stem"))
    for left, right in blocks:
        residual = np.maximum(0, convolve(h, left, "blocks"))
        h = np.maximum(0, h + 0.5 * convolve(residual, right, "blocks"))
    hidden = h.reshape(len(h), -1)
    logits = cast(hidden, "head") @ cast(policy, "head")
    values = np.tanh(cast(hidden, "value") @ cast(value, "value"))
    out = np.concatenate((logits, values), axis=1)
    if not np.isfinite(out).all():
        raise ValueError("non-finite reference output")
    return out


def legal_mask(actions_rows, rows):
    n = _checked_int(rows, 1, "rows")

    def sequence(items, ndim):
        return isinstance(items, (list, tuple)) or (
            isinstance(items, np.ndarray) and items.ndim == ndim and items.dtype != bool
        )

    if not sequence(actions_rows, 2) or len(actions_rows) != n:
        raise ValueError("invalid legal actions")
    legal = np.zeros((n, SLOTS), bool)
    for i, actions in enumerate(actions_rows):
        if not sequence(actions, 1):
            raise ValueError("invalid legal actions")
        if len(actions) == 0:
            raise ValueError("empty move set")
        for slot in actions:
            if not _is_int(slot) or not 0 <= slot < SLOTS or legal[i, slot]:
                raise ValueError("invalid legal actions")
            legal[i, slot] = True
    return legal


def best_moves(output, legal):
    mask = np.asarray(legal)
    if mask.shape[1:] != (SLOTS,) or mask.dtype != bool:
        raise ValueError("invalid legal mask")
    if not len(mask) or not mask.any(-1).all():
        raise ValueError("empty move set")
    out = _numeric(output, "network output", (mask.shape[0], SLOTS + 1))
    return np.where(mask, out[:, :-1], -np.inf).argmax(-1)


def _rounding_probe(weights, x, target):
    # Only a small probe is needed to distinguish rounding sites. Test choices on every row above.
    sample = x[:8]
    expected = target[: len(sample)]
    stages = ("stem", "blocks", "head", "value")
    fits = []
    for flags in product((False, True), repeat=4):
        reduced = [layer for layer, use in zip(stages, flags, strict=True) if use]
        for rounding in (True, False):
            result = reference(weights, sample, reduced, rounding)
            fits.append((np.sqrt(((expected - result) ** 2).mean()), reduced, rounding))
    rms, reduced, rounding = min(fits)
    print(
        f"Closest rounding probe {reduced}, nearest {rounding}, RMS {rms:.5g}",
        flush=True,
    )


def diagnose(weights, features, burn, observed, name="Burn"):
    jax, _, _ = _load_jax()
    x = np.asarray(features)
    host_weights = _host_arrays(weights)
    full = reference(host_weights, x)
    with jax.default_matmul_precision("highest"):
        high = jax.device_get(forward(weights, features))
    np.testing.assert_allclose(high, full, atol=TOLERANCE, rtol=0, equal_nan=False)
    diagnose_numpy(
        host_weights, x, burn, full, name, (("JAX", observed), ("JAX highest", high))
    )


def diagnose_numpy(weights, features, burn, full, name="Burn", others=()):
    for label, out in ((name, burn), *others):
        delta = np.abs(out - full)
        print(
            f"{label} vs double, max logits {delta[:, :-1].max():.5g}, "
            f"value {delta[:, -1].max():.5g}, RMS {np.sqrt((delta**2).mean()):.5g}",
            flush=True,
        )
    _rounding_probe(_host_arrays(weights), np.asarray(features), burn)


def warm(times):
    ordered = sorted(times[1:])
    return statistics.median(ordered), ordered[-1 - len(ordered) // 20]


def setup_ms(data, field):
    ms = data.get(field)
    if ms is not None and (type(ms) not in (int, float) or not 0 <= ms < math.inf):
        raise ValueError(f"invalid {field}")
    return ms


def check_device(data, platform, gate):
    # Keep old exports usable for accuracy checks.
    if data.get("backend", None if gate else platform) != platform:
        raise ValueError("use matching Burn and JAX devices for a timing comparison")
    build = data.get("build")
    release = isinstance(build, dict) and build.get("debug_assertions") is False
    if gate and (not release or platform not in {"cpu", "gpu"}):
        raise ValueError("a timing gate requires a release build of othello")


def _check_timing_matrix(data):
    """Match the packed path and the three prefixes emitted by othello/bench.rs."""
    gpu = data["backend"] == "gpu"
    feature, name = ("cuda-fast", "cuDNN") if gpu else ("cpu-fast", "Winograd")
    flag = feature.replace("-", "_")
    if data["build"].get(flag) is not True or type(data.get("reduce")) is not bool:
        raise ValueError(f"rebuild othello with --features {feature}")
    batches = data["batches"]
    if len(batches) != 3 or not all(isinstance(b, dict) for b in batches):
        raise ValueError("expected all three othello batches")
    counts = set()
    for n, batch in zip((1, 32, 128), batches, strict=True):
        if _checked_int(batch.get("rows"), 1, "rows") != n:
            raise ValueError("expected 1, 32, and 128 boards in order")
        for key, width in (("features", BOARD * BOARD * PLANES), ("actions", 1)):
            full = batches[-1].get(key)
            if not isinstance(full, list) or batch.get(key) != full[: n * width]:
                raise ValueError(f"{n} boards must use the same {key} prefix")
        packed = batch.get("packed")
        if (
            not isinstance(packed, dict)
            or packed.get("name") != name
            or packed.get("upload") is not gpu
        ):
            raise ValueError(f"expected {name} with upload={gpu}")
        for record in (batch, packed):
            series = _validate_times(record.get("ms"))
            if min(series) <= 0:
                raise ValueError("expected positive inference times")
            counts.add(len(series))
    if len(counts) != 1:
        raise ValueError("inconsistent inference repeat counts")


def compare(batch, weights, diagnostic=False, backend="jax"):
    if backend not in ("jax", "numpy"):
        raise ValueError(f"unknown backend: {backend}")
    if not isinstance(batch, dict):
        raise TypeError("invalid batch record")
    n = _checked_int(batch.get("rows"), 1, "rows")
    shape = n, BOARD, BOARD, PLANES
    host_features = _float32_array(batch.get("features"), shape, "features")
    legal = legal_mask(batch.get("actions"), n)

    parsed_variants = []
    for key in ("burn", "packed", "graph"):
        if key == "burn":
            record, name, upload = batch, "Burn", False
        elif key not in batch:
            continue
        else:
            record = batch[key]
            name = record.get("name") if isinstance(record, dict) else None
            if not isinstance(name, str) or not name:
                raise ValueError(f"invalid {key} record")
            upload = record.get("upload", name == "cuDNN")
            if type(upload) is not bool:
                raise ValueError(f"invalid {key} input residency")
        shape = n, SLOTS + 1
        expected = _float32_array(record.get("output"), shape, "network output")
        timed = backend == "jax" or "ms" in record
        rust = _validate_times(record.get("ms")) if timed else None
        parsed_variants.append(
            (key, name, expected, rust, setup_ms(record, "setup_ms"), upload)
        )

    if backend == "jax":
        jax, jnp, _ = _load_jax()
        run_times = parsed_variants[0][3]
        features = jnp.asarray(host_features, jnp.float32)
        jax.block_until_ready((weights, features))
        reference_output = None
        timings = {}
        # Only the cuDNN path uploads the board at every prediction.
        for upload in dict.fromkeys(v[-1] for v in parsed_variants):

            def evaluate(upload=upload):
                x = jax.device_put(host_features) if upload else features
                return forward(weights, x)

            times = []
            for _ in run_times:
                ms, observed = milliseconds(evaluate)
                times.append(ms)
                if reference_output is None:
                    reference_output = observed
                elif not np.array_equal(observed, reference_output):
                    raise ValueError("inconsistent JAX predictions")
            timings[upload] = times
    else:
        observed = reference(weights, host_features)
        timings = {}

    choices = best_moves(observed, legal)
    passed = None
    for key, name, expected, rust, setup, upload in parsed_variants:
        times = timings.get(upload)
        changed = int(np.sum(choices != best_moves(expected, legal)))
        delta = np.abs(expected - observed)
        strict = bool(changed == 0 and np.max(delta) <= TOLERANCE)
        summary = (
            f"max error logits {delta[:, :-1].max():.4g}, "
            f"values {delta[:, -1].max():.4g}, "
            f"different moves {changed}/{n}, strict {strict}"
        )
        prefix = f"{name} vs NumPy reference"
        if rust is not None:
            median, p95 = warm(rust)
            prefix = f"first/median {name} {rust[0]:.4f}/{median:.4f} ms"
            if setup is not None:
                prefix += f", setup {setup:.4f} ms"
            if times is not None:
                jmed, jp95 = warm(times)
                # Both input paths share one JAX compilation per shape.
                if key == "burn":
                    prefix += f", JAX first {times[0]:.4f} ms"
                prefix += f", JAX median {jmed:.4f} ms, p95 {p95:.4f}/{jp95:.4f} ms"
                if upload:
                    prefix += ", uploads on both sides, shared JAX executable"
                if key == "packed":
                    passed = len(rust) == len(times) and median <= jmed and p95 <= jp95
            else:
                prefix += ", NumPy reference"
        print(f"{n} boards, {prefix}, {summary}", flush=True)
        if diagnostic:
            probe = diagnose if backend == "jax" else diagnose_numpy
            x = features if backend == "jax" else host_features
            probe(weights, x, expected, observed, name=name)
        elif not strict:
            np.testing.assert_allclose(
                observed, expected, rtol=0, atol=TOLERANCE, equal_nan=False
            )
            raise ValueError("different legal recommendations")
    return passed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--backend", choices=("jax", "numpy"), default="jax")
    parser.add_argument("--diagnose", action="store_true", help="probe rounding errors")
    parser.add_argument(
        "--require-no-slower",
        action="store_true",
        help="require packed median and p95 at most JAX for all three batches",
    )
    args = parser.parse_args(argv)
    if args.require_no_slower and (args.backend != "jax" or args.diagnose):
        parser.error("latency checks require strict JAX comparison")
    return args


def main(argv=None):
    args = parse_args(argv)
    use_jax = args.backend == "jax"
    if use_jax:
        jax, _, _ = _load_jax()
        print(f"JAX {jax.__version__} on {jax.devices()[0].device_kind}", flush=True)
    else:
        print(f"NumPy {np.__version__} float64 reference", flush=True)
    issues = []
    for path in args.inputs:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise TypeError("invalid benchmark document")
        batches = data.get("batches")
        if not isinstance(batches, list) or not batches:
            raise ValueError("missing batches")
        if use_jax:
            check_device(data, jax.default_backend(), args.require_no_slower)
        if args.require_no_slower:
            _check_timing_matrix(data)
        params = parameters(data) if use_jax else host_parameters(data)
        print(f"Width {data['width']}, blocks {data['blocks']}", flush=True)
        packed_setup = setup_ms(data, "packed_setup_ms")
        if packed_setup is not None:
            print(f"Packed setup across all batches {packed_setup:.4f} ms", flush=True)
        mode = nullcontext()
        if use_jax and data.get("reduce"):
            mode = jax.default_matmul_precision("highest")
        with mode:
            for batch in batches:
                passed = compare(batch, params, args.diagnose, args.backend)
                if args.require_no_slower and not passed:
                    issues.append(f"{path}, {batch['rows']} boards")
    if issues:
        raise SystemExit("Packed timing slower or missing for " + ", ".join(issues))


if __name__ == "__main__":
    main()
