"""Prepare resident, chronological and host deliveries for the forecast kernels."""

from array import array
from dataclasses import dataclass

from block_pack import launch
from runtime import Allocations


@dataclass(frozen=True)
class Spec:
    method: str
    stride: int = 0
    rounds: int = 0
    start: int = 0

    def shape(self, h, b):
        if not 1 <= h <= 2048 or h & (h - 1) or not 1 <= b <= 1024:
            raise ValueError("expected a power-of-two horizon and a valid batch")
        if self.method in ("full", "root"):
            if self.stride or self.rounds or self.start:
                raise ValueError("serial methods take no block options")
            return f"serial_{self.method}", (b + 31) // 32, 32, 0
        if self.rounds >= 2**31:
            raise ValueError("excessive round count")
        return launch(h, b, self.stride, self.method, self.rounds, self.start)

    def sizes(self, h, b):
        self.shape(h, b)
        rows = 10 * h * b
        out = 6 * b * (1 if self.method == "root" else h)
        sizes = {"rows": rows, "tail": 3 * b, "out": out}
        if self.stride:
            sizes.update(packed=rows, values=out, links=3 * b * (h // self.stride))
        return sizes


def transpose(h, b, stride, pack):
    name, width = ("blocks_pack", 10) if pack else ("blocks_unpack", 6)
    return (name, (width * h * b + 127) // 128, 128, 0), [h, b, stride]


def doubles(n):
    return array("d", [0.0]) * n


class Batch(Allocations):
    """Allocate once and bind a definite shape. All commands use a single stream."""

    def __init__(self, gpu, h, b, spec):
        super().__init__(gpu)
        self.h, self.b, self.spec = h, b, spec
        self.shape = spec.shape(h, b)
        self.sizes = spec.sizes(h, b)
        self.output = doubles(self.sizes["out"])

    def setup(self, rows, tail):
        h, b, spec = self.h, self.b, self.spec
        for name, count in self.sizes.items():
            self.allocate(name, count)
        self.upload = [
            self.bind_copy("rows", rows, upload=True),
            self.bind_copy("tail", tail, upload=True),
        ]
        self.download = [self.bind_copy("out", self.output)]
        self.pack = []
        self.unpack = []
        if spec.stride:
            shape, params = transpose(h, b, spec.stride, True)
            self.pack.append(self.bind_kernel(shape, ["rows", "packed"], params))
            shape, params = transpose(h, b, spec.stride, False)
            self.unpack.append(self.bind_kernel(shape, ["values", "out"], params))
            args = ["packed", "tail", "values", "links"]
            dims = [h, b, spec.rounds, spec.start]
        else:
            args = ["rows", "tail", "out"]
            dims = [h, b]
        self.solve = [self.bind_kernel(self.shape, args, dims)]
        self.common = self.pack + self.solve + self.unpack
        self.host = self.upload + self.common + self.download

    def copy(self, name):
        target = doubles(self.sizes[name])
        call, args = self.bind_copy(name, target)
        call(*args)
        return target

    def footprint(self):
        """Count data allocations only, excluding context, modules and shared SRAM."""
        return {
            "full_bytes": self.allocated,
            "resident_bytes": 8
            * sum(
                v
                for k, v in self.sizes.items()
                if not self.spec.stride or k not in ("rows", "out")
            ),
            "upload_bytes": 8 * (self.sizes["rows"] + self.sizes["tail"]),
            "download_bytes": 8 * self.sizes["out"],
        }
