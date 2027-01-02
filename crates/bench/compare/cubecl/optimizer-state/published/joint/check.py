"""Check the historical JAX workers on CPU without running the benchmark timer."""

import argparse
import ast
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
from contextlib import chdir
from pathlib import Path

from stage import SOURCES, WORKER, stage

os.environ.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false")
import jax
import numpy as np

LAKE = "f3883101a7bd33c6ff9e0e6e44d99b670441d2e5627c44d129507a893e9f8cf9"
CONTROLS = "c08aeab68a8e5abd433fa131dbded5dc3b357959aed62b2c833fc60e04102c3f"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path / name / WORKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kernel(mod, spec):
    init, step = mod.updates(spec, checked=True, powi=True, controls=True)
    unroll = 1

    def scan(state, rows, control):
        return jax.lax.scan(
            step, state, (rows, control), unroll=min(unroll, control.shape[0])
        )

    return init, jax.jit(scan)


def scan_ast(path, parent):
    tree = ast.parse(path.read_text())
    outer = next(x for x in tree.body if getattr(x, "name", None) == parent)
    return ast.dump(next(x for x in outer.body if getattr(x, "name", None) == "scan"))


def products(hlo):
    # For rank-two (M,K) and (K,N) inputs, including transposes, the product
    # of the two input sizes and the output size is (M*K*N)**2.
    counts = []
    for line in hlo.splitlines():
        if "stablehlo.dot_general" in line:
            shapes = re.findall(r"tensor<(\d+)x(\d+)xf32>", line)
            if len(shapes) != 3:
                raise ValueError(f"expected three f32 matrices in {line}")
            size = math.prod(int(n) for shape in shapes for n in shape)
            counts.append(math.isqrt(size))
    return sorted(counts)


def shapes(spec, inputs):
    def f32(*shape):
        return jax.ShapeDtypeStruct(shape, np.float32)

    b, h, w = spec["batch"], spec["hidden"], spec["group_steps"]
    weights = (f32(inputs, h), f32(h), f32(h, 4), f32(4))
    x = f32(w, b, inputs)
    actions = jax.ShapeDtypeStruct((w, b), np.int32)
    order = jax.ShapeDtypeStruct((w, b, 4), np.int32)
    fields = (f32(w, b),)
    if spec["method"] != "returns":
        fields = x, order, f32(w, b), f32(w, b)
    return weights, (x, actions, *fields), f32(w, 4)


def lower(mods, spec, inputs):
    weights, rows, block = shapes(spec, inputs)
    method, b, h = spec["method"], spec["batch"], spec["hidden"]
    results = {}
    control = None
    for name, mod in mods.items():
        init, run = kernel(mod, spec)
        graph = run.lower(jax.eval_shape(init, weights), rows, block)
        hlo = str(graph.compiler_ir("stablehlo"))
        if name == "control":
            control = hlo
        if method != "double" and hlo != control:
            raise ValueError(f"{name} changed {method}")
        # Each online layer has one product per row. Backpropagation needs
        # two products at the output layer and one at the input layer.
        x, y = b * inputs * h, b * h * 4
        merged = method == "double" and name != "control"
        expected = [2 * x, 2 * y] if merged else [x, y]
        if method != "returns":
            expected += [x, y]
        if method == "double" and not merged:
            expected += [x, y]
        factor = 2 if merged and name == "naive" else 1
        expected += [factor * k for k in (x, y, y)]
        work = products(hlo)
        if work != sorted(expected):
            raise ValueError(f"unexpected {method} dots for {name}: {work}")
        results[name] = {"dots": len(work), "multiplications": sum(work)}
    return results


def prepare(solo, path, worker):
    case = solo.design("lake")
    rust = solo.read_values(path, case)
    if rust["gamma"] != 0.95 or rust["learning_rate"] != solo.DEFAULT_RATE:
        raise ValueError("wrong prefix")
    record = solo.values_record(rust, case)
    controls = solo.schedule(worker, case, solo.rates(case, rust))
    if solo.canonical(record) != LAKE or solo.digest(controls.tobytes()) != CONTROLS:
        raise ValueError("wrong Lake replay or schedule")
    (weights, groups, _, host), _ = worker.prepare(
        record | {"jax_compact": False, "jax_powi": False}
    )
    if host is not None or len(groups) != 2:
        raise ValueError("expected two resident groups")
    return weights, groups[0], controls


def prefix(mod, solo, weights, rows, controls):
    case = solo.design("lake")
    init, run = kernel(mod, solo.request(case))
    rows2 = jax.tree.map(lambda a: a[:2], rows)
    state, rows2 = jax.block_until_ready((init(weights), rows2))
    snapshots = {}
    calls = ("prefix", 0, 2, rows2), ("group", 2, case["width"], rows)
    for key, offset, n, batch in calls:
        block = jax.device_put(controls[offset : offset + n].copy())
        state, losses = run(state, batch, block)
        values = np.asarray(losses)
        jax.block_until_ready(state)
        params, target = solo.snapshot(jax, state, offset + n)
        if np.array_equal(params, target):
            raise ValueError("missing target lag")
        snapshots[key] = (values, *jax.device_get(state))
    return snapshots


def smoke(mods, solo, prepared):
    out = {}
    fields = ("losses", "online", "target", "first", "second", "step")
    for name, mod in mods.items():
        data = prefix(mod, solo, *prepared)
        if name == "control":
            control = data
        solo.require(jax.tree.structure(data) == jax.tree.structure(control), "tree")
        deltas = {}
        for key, snapshot in data.items():
            for field, got, ref in zip(fields, snapshot, control[key], strict=True):
                peak = 0.0
                leaves = jax.tree.leaves(got), jax.tree.leaves(ref)
                for x, y in zip(*leaves, strict=True):
                    solo.require(x.shape == y.shape and x.dtype == y.dtype, "layout")
                    solo.require(np.isfinite(x).all() and np.isfinite(y).all(), field)
                    np.testing.assert_allclose(x, y, rtol=solo.RTOL, atol=solo.ATOL)
                    peak = max(peak, float(np.max(np.abs(x - y))))
                deltas[f"{key}_{field}"] = peak
        out[name] = deltas
    return out


def check(folder, args):
    stage(folder)
    sys.path.insert(0, str(folder / "control"))
    with chdir(folder / "control"):
        import solo_jax as solo

    solo.configure_jax(jax)
    solo.require(jax.default_backend() == "cpu" and not jax.config.x64_enabled, "CPU")
    scan = scan_ast(Path(solo.__file__), "advance")
    solo.require(scan == scan_ast(Path(__file__), "kernel"), "different scan")
    mods = {name: load(folder, name) for name in SOURCES}
    lake = solo.request(solo.design("lake"))
    cliff = solo.request(solo.design("cliff"))
    out = {
        "jax": jax.__version__,
        "numpy": np.__version__,
        "double": lower(mods, lake, 16),
        "dqn": lower(mods, cliff, 48),
        "returns": lower(mods, lake | {"method": "returns"}, 16),
    }
    if args.values:
        prepared = prepare(solo, args.values, mods["control"])
        out["input_sha256"] = LAKE
        out["controls_sha256"] = CONTROLS
        if not args.lower_only:
            out["max_abs"] = smoke(mods, solo, prepared)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--values", type=Path, help="also check a saved Lake replay")
    cli.add_argument("--lower-only", action="store_true", help="skip numerical replay")
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp).resolve() / "workers", cli.parse_args())
