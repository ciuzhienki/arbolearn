"""No driver. Check packing, endpoint laws, raw bindings and optional CPU binaries."""

import ctypes as ct
import math
import random
import subprocess
import sys
from array import array

from device import Batch
from wire import H, M, Packet, model, packed, reference, require, threshold, time_order


def example(b, mode):
    get = random.Random(1328 + mode).getrandbits
    cuts = array("I", (get(31) for _ in range(6 * H)))
    tickets = array("I", (get(31) for _ in range(2 * b * H)))
    rewards = array(
        "d", (-0.0 if i % 7 == 0 else get(13) / 8 - 512 for i in range(4 * H))
    )
    starts = array("Q", ((i + mode) % 2 for i in range(b)))
    if mode:
        for t in range(H):
            u = (0, 1, M - 2, M - 1)[t % 4]
            z = (M - 1, M - 2, 1, 0)[t % 4]
            for i in range(b):
                tickets[i * H + t] = u
                tickets[(i + b) * H + t] = z
            for s in (0, 1):
                cuts[s * H + t] = u + s
                for a in (0, 1):
                    values = (0, s * M, (1 - s) * M, M * ((t // 31) & 1), z + (a ^ s))
                    cuts[(2 + 2 * s + a) * H + t] = values[mode]
    return Packet(
        cuts.tobytes(), rewards.tobytes(), tickets.tobytes(), starts.tobytes()
    )


class Memory:
    """Emulate copies and inspect kernel shapes. Do not dispatch any kernel."""

    def __init__(self):
        self.lib = self
        self.buffers = {}

    def function(self, name):
        return name

    def cuMemAlloc_v2(self, address, size):
        address.value = len(self.buffers) + 1
        self.buffers[address.value] = bytes(size)

    def cuMemFree_v2(self, address):
        del self.buffers[address.value]

    def cuMemcpyHtoD_v2(self, address, view, size):
        require(len(self.buffers[address.value]) == size)
        self.buffers[address.value] = ct.string_at(view, size)

    def cuMemcpyDtoH_v2(self, view, address, size):
        require(len(self.buffers[address.value]) == size)
        ct.memmove(view, self.buffers[address.value], size)

    def cuLaunchKernel(self, *_):
        raise RuntimeError("shape check only")


def bindings(pkt, data, masks):
    from runtime import submit

    gpu = Memory()
    n = pkt.b * H
    for alt in (False, True):
        with Batch(gpu) as batch:
            batch.setup(pkt, time_major=alt)
            submit(batch.upload + batch.clear + batch.invalidate)
            mem = {name: ptr.value for name, (ptr, _) in batch.buffers.items()}
            require(
                gpu.buffers[mem["ticket"]] == (time_order(pkt) if alt else pkt.ticket)
            )
            require(gpu.buffers[mem["cuts"]] == pkt.cuts)
            require(gpu.buffers[mem["reward"]] == pkt.reward)
            require(gpu.buffers[mem["start"]] == pkt.start)
            require(gpu.buffers[mem["trace"]] == b"\xff" * (8 * n))
            require(
                batch.allocated == 56 * H + 8 * pkt.b + 24 * n + (0 if alt else n // 2)
            )
            raw = data
            if alt:
                ids = [i * H + t for t in range(H) for i in range(pkt.b)]
                trace = memoryview(data)[: 8 * n].cast("I")
                earned = memoryview(data)[8 * n :].cast("Q")
                raw = array("I", (trace[j + k] for k in (0, n) for j in ids)).tobytes()
                raw += array("Q", (earned[j] for j in ids)).tobytes()
            else:
                gpu.buffers[mem["cache"]] = masks
                require(
                    batch.commands["split"]
                    == batch.commands["pack"] + batch.commands["ready"]
                )
            gpu.buffers[mem["trace"]] = raw[: 8 * n]
            gpu.buffers[mem["earned"]] = raw[8 * n :]
            submit(batch.download + batch.download_cache)
            require(batch.result() == data and (alt or batch.cache() == masks))


def checks():
    require(threshold(0.5 / M) == 0 and threshold(1.5 / M) == 2)
    require(threshold(0) == 0 and threshold(1) == M)
    for x in (-0.01, 1.01, math.nan, math.inf):
        try:
            threshold(x)
        except ValueError:
            continue
        raise RuntimeError("accepted invalid probability")
    rows = [0.25, 0.125, -0.75, 0.375, 0.75, 0.125, 0.1, 0.25, 0.25, 0.1] * H
    cuts, reward = model(rows, [0, 0, 0, 0, 0.25, 0.75] * H)
    require(
        list(memoryview(cuts).cast("I")[::H])
        == [M * x // 8 for x in (2, 6, 1, 2, 4, 6)]
    )
    require(list(memoryview(reward).cast("d")[::H]) == [0.25, 1, -0.5, -0.25])


def run(host=None, simulator=None):
    checks()
    if host:
        subprocess.run([host], check=True)
    for b, modes in ((1, range(5)), (8, (0, 4)), (32, (0, 2))):
        for mode in modes:
            pkt = example(b, mode)
            data, masks = reference(pkt), packed(pkt)
            bindings(pkt, data, masks)
            if host:
                for args, expected in (
                    ([host, str(b)], data),
                    ([simulator, str(b), "--cache"], data + masks),
                ):
                    require(
                        subprocess.check_output(args, input=pkt.encode()) == expected
                    )
            print("checked", b, mode)


if __name__ == "__main__":
    require(len(sys.argv) in (1, 3))
    run(*sys.argv[1:])
