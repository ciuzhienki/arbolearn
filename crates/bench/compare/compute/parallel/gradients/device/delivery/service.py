"""Build the signed update from ordered tickets and integer replies."""

import ctypes as ct
import random
import sys
from array import array
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import capture
from native import Batch, compare
from packets import (
    HIGH,
    LOW,
    STRIDE,
    UNIT,
    WIDTH,
    K,
    draw,
    fixture,
    page,
    reference,
    require,
)
from runtime import Allocations
from samples import complete, times

PATHS = ("host", "fresh", "reuse", "cache")
METHODS = ("one", "four", "gpu")


def source():
    return capture.source(True) + b"\n" + (HERE / "feed.cu").read_bytes()


def generated(index):
    """Separate the original integer draw clock from synthetic reply generation."""
    rng = random.Random(673201 + index)
    requests, draws = [], []
    for i in range(256):
        prior = [1] * WIDTH
        if i % 3 == 1:
            prior = [rng.randrange(1, 1025) for _ in prior]
        if i % 3 == 2:
            prior[rng.randrange(WIDTH)] = 2 * WIDTH
        start = clock()
        plan = draw.plan([x * LOW for x in prior], [x * HIGH for x in prior], K, rng)
        draws.append(clock() - start)
        replies = {j: rng.randrange(-UNIT, UNIT + 1) for j in plan.needs}
        requests.append(fixture(prior, plan.lists, replies))
    require(requests == page(index), "generator drift")
    return requests, draws


def words(values):
    """The shared transport uses 8-byte words. Preserve integer bits, including signs."""
    require(values.itemsize == 4 and sys.byteorder == "little", "integer layout")
    if len(values) % 2:
        values.append(0)
    result = array("d")
    result.frombytes(values.tobytes())
    return result


def replies(packets):
    values = array("i")
    for r in packets:
        for i in sorted(r.answers):
            values.extend(r.answers[i])
    return words(values)


def encode(packets):
    state = array("d")
    plan = array("i", [0]) * (2 * len(packets))
    offset = 0
    for i, r in enumerate(packets):
        logits, scalar = r.student()
        n, total = len(logits), sum(r.prior)
        state.extend((n, scalar))
        for row in ([x / total for x in r.prior], logits):
            state.extend(row)
            state.extend([float("nan")] * (WIDTH - n))
        plan[2 * i], plan[2 * i + 1] = len(plan), offset
        offset += len(r.answers)
        plan.append(len(r.answers))
        plan.extend(map(len, r.lists))
        plan.extend(sorted(r.answers))
        for ids in r.lists:
            plan.extend(ids)
    return {"state": state, "plan": words(plan), "reply": replies(packets)}


class PacketSet:
    def __init__(self, name, packets, tensors):
        alternate = [
            fixture(r.prior, r.lists, {i: -q for i, (_, q) in r.answers.items()})
            for r in packets
        ]
        self.batch = b = Batch(packets, True)
        self.new = Batch(alternate, True)
        self.truth = [[reference(r) for r in p] for p in (packets, alternate)]
        require(b.indices == self.new.indices and b.count, "active batch")
        self.empty = array("d", [float("nan")]) * len(b.data)
        self.seeds = [self.empty, self.empty[:], b.data, b.data]
        for pos in range(0, len(b.data), STRIDE):
            for start, n in [(0, 1), (2, 1 + WIDTH), (3 + WIDTH * 2, WIDTH)]:
                k = pos + start
                self.seeds[1][k : k + n] = b.data[k : k + n]
        self.tensors = tensors
        start = clock()
        self.input = encode([packets[j] for j in b.indices])
        elapsed = clock() - start
        self.input["changed"] = replies([alternate[j] for j in b.indices])
        self.data = {
            "name": name,
            "input": b.describe(),
            "encode_ns": elapsed,
            "fallback_ns": b.fallback_ns,
            "sizes": {k: len(v) * 8 for k, v in self.input.items()},
            "hashes": {k: sha256(v).hexdigest() for k, v in self.input.items()},
            "outputs": {},
        }

    def verify(self, method, path, train, rows, out):
        changed = path == 2
        b = self.new if changed else self.batch
        require(rows.tobytes() == b.data.tobytes(), "layout mismatch")
        digest = sha256(out).hexdigest()
        key = (
            f"{method}_{'new' if changed else 'fixed'}_{'step' if train else 'target'}"
        )
        save = self.data["outputs"]
        if key not in save:
            compare(b, self.truth[int(changed)], out, train)
            if digest not in self.tensors:
                self.tensors[digest] = out.tobytes()
            save[key] = digest
        require(save[key] == digest, "step or cache changed")


def library(path):
    fn = ct.CDLL(str(path.resolve())).deliver
    fn.argtypes = [ct.c_void_p] * 7 + [ct.c_int] * 4
    fn.restype = ct.c_int

    def workers(value, _, args):
        require(value == args[-1], "worker count")

    fn.errcheck = workers
    return fn


class Host:
    def __init__(self, request, quad, fn, method):
        self.request, self.method = request, method
        self.threads = {"sim": 0, "one": 1, "four": 4}[method]
        self.quad, self.fn = quad, fn
        self.rows = request.empty[:]
        self.out, self.blank = request.batch.poison(), request.batch.poison()
        self.saved = self.out[:]

    def call(self, path, train=True, timed=False):
        packet = self.request
        self.rows[:] = packet.seeds[path]
        self.out[:] = self.blank
        inp = packet.input
        buffers = (
            self.rows,
            inp["state"],
            inp["plan"],
            inp["changed" if path == 2 else "reply"],
            self.quad,
            self.out,
            self.saved,
        )
        pointers = [(ct.c_double * len(v)).from_buffer(v) for v in buffers]
        args = [*pointers, packet.batch.count, path, int(train), self.threads]
        if timed:
            trace = capture.measure_cpu((self.fn, args), self.out, self.blank)
        else:
            start = clock()
            self.fn(*args)
            if not train and path == 0:
                self.saved[:] = self.out
            trace = clock() - start
        packet.verify(self.method, path, train, self.rows, self.out)
        return trace


class Accelerator(Allocations):
    def setup(self, request, quad):
        self.request = request
        self.out = request.batch.poison()
        self.blank = self.out[:]
        n = request.batch.count
        names = {
            **request.input,
            "quad": quad,
            "out": self.out,
            "saved": self.out,
            "rows": request.empty,
        }
        for key, data in names.items():
            self.allocate(key, len(data))
        self.up = {k: self.bind_copy(k, v, upload=True) for k, v in names.items()}
        self.clear = self.bind_copy("out", self.blank, upload=True)
        self.clear_saved = self.bind_copy("saved", self.blank, upload=True)
        self.down = {k: self.bind_copy(k, self.out) for k in ("saved", "out")}
        self.inspected = request.empty[:]
        self.layout = self.bind_copy("rows", self.inspected)
        self.reset_rows = [
            self.bind_copy("rows", a, upload=True) for a in request.seeds
        ]
        self.step = self.bind_kernel(("ticket_step", n, 128, 0), ["rows", "out"], [])
        self.restore = self.bind_kernel(
            ("delivery_restore", n, 128, 0), ["saved", "out"], []
        )
        complete(self.gpu, [self.up["quad"]])

    def call(self, path, train=True, timed=False):
        packet = self.request
        dst = "saved" if not train and path == 0 else "out"
        if path == 3:
            ops = [self.restore]
        else:
            replies_key = "changed" if path == 2 else "reply"
            uploads = ["state", "plan", replies_key][path:]
            ops = [self.up[k] for k in uploads]
            shape = ("delivery_build", packet.batch.count, 128, 0)
            keys = ["rows", "state", "plan", replies_key, "quad", dst]
            ops.append(self.bind_kernel(shape, keys, [path]))
        if train:
            ops.append(self.step)
        deliver = path == 0 and train
        if deliver:
            ops.append(self.down[dst])

        def reset():
            self.out[:] = self.blank
            clear = self.clear_saved if dst == "saved" else self.clear
            complete(self.gpu, [self.reset_rows[path], clear])

        def capture_result():
            if not deliver:
                complete(self.gpu, [self.down[dst]])
            return sha256(self.out).hexdigest()

        if timed:
            trace = times(self.gpu, ops, reset, capture_result)
            require(capture_result() == trace["warm_digest"], "device group")
        else:
            reset()
            start = clock()
            complete(self.gpu, ops)
            trace = clock() - start
            capture_result()
        complete(self.gpu, [self.layout])
        packet.verify("gpu", path, train, self.inspected, self.out)
        return trace
