"""CUDA submission plans. Importing this file does not load a driver."""

import sys
from array import array
from contextlib import ExitStack, contextmanager
from pathlib import Path

from wire import H, Packet, path_order, require, time_order

HERE = Path(__file__).resolve().parent
LIB = HERE.parent / "blocks" / "kernel"
if LIB.is_dir():
    sys.path.insert(0, str(LIB))

from runtime import Allocations, Device


def source():
    return (HERE / "forward.cu").read_bytes()


@contextmanager
def device():
    with ExitStack() as stack:
        yield Device(stack, source())


def words(data):
    # The existing allocator binds binary64 arrays. Preserve raw integer payloads.
    out = array("d")
    out.frombytes(data)
    return out


class Batch(Allocations):
    """Call setup inside a with block. All submissions use the default stream."""

    def setup(self, packet, *, time_major=False):
        require(not self.buffers and type(packet) is Packet)
        self.b = b = packet.b
        self.time_major = time_major
        n = H * b
        self.upload, self.clear, self.download = [], [], []
        self.invalidate, self.download_cache = [], []
        self.host = {}
        inputs = {
            "cuts": packet.cuts,
            "reward": packet.reward,
            "ticket": time_order(packet) if time_major else packet.ticket,
            "start": packet.start,
        }
        for name, raw in inputs.items():
            self.allocate(name, len(raw) // 8)
            self.upload.append(self.bind_copy(name, words(raw), upload=True))
        for name in ["trace", "earned"] if time_major else ["trace", "earned", "cache"]:
            count = n // 16 if name == "cache" else n
            self.allocate(name, count)
            self.host[name] = words(bytes(8 * count))
            poison = self.bind_copy(name, words(b"\xff" * (8 * count)), upload=True)
            read = self.bind_copy(name, self.host[name])
            if name == "cache":
                self.invalidate.append(poison)
                self.download_cache.append(read)
            else:
                self.clear.append(poison)
                self.download.append(read)

        def bind(name, grid, threads, arg="ticket"):
            buffers = ["cuts", "reward", arg, "start", "trace", "earned"]
            return [self.bind_kernel(("trace_" + name, grid, threads, 0), buffers, [b])]

        if time_major:
            self.commands = {"time": bind("time", 1, 32)}
            return
        pack = [
            self.bind_kernel(
                ("trace_pack", n // 128, 128, 0), ["cuts", "ticket", "cache"], [b]
            )
        ]
        ready = bind("ready", b, 256, "cache")
        self.commands = {
            "direct": bind("direct", 1, 32),
            "warp": bind("warp", b, 32),
            "block": bind("block", b, 256),
            "split": pack + ready,
            "pack": pack,
            "ready": ready,
        }

    def result(self):
        trace = self.host["trace"].tobytes()
        earned = self.host["earned"].tobytes()
        if self.time_major:
            return path_order(trace, earned, self.b)
        return trace + earned

    def cache(self):
        return self.host["cache"].tobytes()
