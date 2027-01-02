"""Prepare mixed batches and evaluate the resident kernel on a CPU."""

import ctypes as ct
import math
import sys
from array import array
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock

from packets import (
    CAP,
    OUTPUT,
    STRIDE,
    TOLERANCE,
    WIDTH,
    K,
    fits,
    pack,
    recover,
    reference,
    require,
)

MODES = ("row", "fold", "warp")


class Batch:
    def __init__(self, packets, pooled=False):
        require(1 <= len(packets) <= 256 and sys.byteorder == "little", "batch")
        self.packets = packets
        self.data = array("d")
        self.indices = []
        self.host = {}
        self.fallback_ns = 0
        start = clock()
        for j, packet in enumerate(packets):
            packet.check()
            if fits(packet, pooled):
                self.indices.append(j)
                self.data.extend(pack(packet, pooled))
            else:
                begin = clock()
                self.host[j] = reference(packet)
                self.fallback_ns += clock() - begin
        self.setup_ns = clock() - start
        self.count = len(self.indices)
        self.pooled = pooled
        for lane, j in enumerate(self.indices):
            row = memoryview(self.data)[lane * STRIDE : (lane + 1) * STRIDE]
            require(recover(row, pooled) == packets[j].lists, "ticket order")

    def poison(self):
        return array("d", [math.nan]) * (OUTPUT * self.count)

    def unpack(self, out, train):
        require(len(out) == OUTPUT * self.count, "size")
        rows = [None] * len(self.packets)
        for j, result in self.host.items():
            rows[j] = result[train]
        for lane, j in enumerate(self.indices):
            k, n = lane * OUTPUT, len(self.packets[j].prior)
            require(all(map(math.isnan, out[k + n : k + WIDTH])), "padding")
            rows[j] = out[k : k + n].tolist() + [out[k + WIDTH]]
        return rows

    def describe(self):
        return {
            "batch": len(self.packets),
            "fallback": list(self.host),
            "digest": sha256(self.data).hexdigest(),
            "tickets": sum(sum(map(len, r.lists)) for r in self.packets),
            "paid": sum(len(r.answers) for r in self.packets),
            "max_length": max(max(map(len, r.lists)) for r in self.packets),
        }


def compare(batch, truth, out, train):
    errors = [0.0] * 3
    for actual, pair in zip(batch.unpack(out, train), truth, strict=True):
        expected = pair[train]
        require(all(map(math.isfinite, actual + expected)), "nonfinite")
        diffs = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
        errors[0] = max(errors[0], *diffs[:-1])
        errors[1] = max(errors[1], diffs[-1])
        if not train:
            errors[2] = max(errors[2], abs(math.fsum(actual[:-1]) - 1))
    require(max(errors) <= TOLERANCE, f"reference error {errors}")
    return errors


def library(path):
    fn = ct.CDLL(str(Path(path).resolve())).evaluate
    fn.argtypes = [ct.POINTER(ct.c_double)] * 3 + [ct.c_int] * 3
    fn.restype = None
    return fn


def bind(fn, batch, quad, out, train, mode=None):
    require(batch.count and len(out) == batch.count * OUTPUT, "host dimensions")
    order = (K * CAP - K + 2) // 2 if batch.pooled else CAP // 2
    require(len(quad) == order * (order + 1), "quadrature size")
    args = [(ct.c_double * len(v)).from_buffer(v) for v in (batch.data, quad, out)]
    code = 0 if mode is None else MODES.index(mode) + 1
    return fn, [*args, batch.count, code, int(train)]
