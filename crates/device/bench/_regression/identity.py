"""Bind an affine timing comparison to its actual inputs and search options."""

import hashlib
import json
import re


def affine_digest(initial, params, options):
    """Hash logical rows, including dtype and shape, independently of array strides."""
    import numpy as np

    transitions, discounts, head = params
    digest = hashlib.sha256(b"mcts-affine-v1\0")

    def describe(fields):
        data = json.dumps(
            fields, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        digest.update(data + b"\0")

    describe(options)
    for name, values in (
        ("initial", initial),
        ("transitions", transitions),
        ("discounts", discounts),
        ("head", head),
    ):
        array = np.asarray(values)
        if array.dtype.kind not in "fiu":
            raise ValueError(f"expected numeric affine {name}")
        describe((name, array.dtype.str, array.shape))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def check_workloads(label, *workers):
    """Reject missing input evidence even when two workers omit the same field."""
    expected = None
    for worker in workers:
        digest = worker.get("workload_sha256") if isinstance(worker, dict) else None
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"invalid or missing workload_sha256 for {label}")
        if expected is not None and digest != expected:
            raise ValueError(f"mismatched workload_sha256 for {label}")
        expected = digest
