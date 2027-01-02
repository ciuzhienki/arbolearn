"""Connect two repair kernels to the frozen forecast runner on a single device."""

import math
import sys
from array import array
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE.parent / "blocks" / "kernel"
sys.path.insert(0, str(LIB))

import engine
from plan import require
from runtime import Device
from samples import complete

H = 2048
BATCHES = (1, 32)
M = H // 8
NAMES = ("direct", "sparse")
COUNTERS = (
    "first",
    "one",
    "two",
    "three",
    "passes",
    "warps",
    "parallel",
    "prefix",
    "left",
    "inspected",
    "serial",
    "inconsistent",
)


def source():
    files = [LIB / p for p in ("serial.cu", "blocks.cu", "layout.cu")]
    return b"\n".join(p.read_bytes() for p in files + [HERE / "repair.cu"])


@contextmanager
def device():
    with ExitStack() as stack:
        yield Device(stack, source())


class Spec(engine.Spec):
    def shape(self, h, b):
        require(h == H and b in BATCHES, "repair domain")
        if self.method in NAMES:
            require(
                (self.stride, self.rounds, self.start) == (8, 4, 2), "repair schedule"
            )
            return f"blocks_{self.method}_8", b, 256, 32768
        return super().shape(h, b)


FULL = Spec("full")
NEWTON = Spec("newton", 8, 4, 2)
DIRECT, SPARSE = [Spec(name, 8, 4, 2) for name in NAMES]


def fingerprint(data):
    require(all(map(math.isfinite, data)), "invalid answers")
    return sha256(data).hexdigest()


def inspect(gpu, rows, tail, spec, report, captures):
    """Independent launches. Poison outputs, boundary words and counters before use."""
    b = len(tail) // 3
    spec.shape(H, b)
    require(
        spec in (FULL, NEWTON, DIRECT, SPARSE)
        and (not report or spec in (DIRECT, SPARSE)),
        "method",
    )
    with engine.Batch(gpu, H, b, spec) as batch:
        batch.setup(rows, tail)
        name = spec.method
        check = ["out", "links"]
        if spec == FULL:
            batch.sizes["links"] = 3 * M * b
            batch.allocate("links", batch.sizes["links"])
            shape = ("serial_links_8", 1, 32, 0)
            inputs = ["rows", "tail", "out", "links"]
        else:
            check.extend(["values", "packed"])
            shape = batch.shape
            inputs = ["packed", "tail", "values", "links"]
            if report:
                shape = (f"blocks_{name}_stats_8", *shape[1:])
                inputs.append("stats")
                check.append("stats")
                batch.sizes["stats"] = len(COUNTERS) * b
                batch.allocate("stats", batch.sizes["stats"])
        cmd = batch.bind_kernel(shape, inputs, [H, b, 4, 2])
        clear = [
            batch.bind_copy(key, array("d", [math.nan]) * batch.sizes[key], upload=True)
            for key in check
        ]
        complete(
            gpu,
            clear + batch.upload + batch.pack + [cmd] + batch.unpack + batch.download,
        )
        values, links = batch.output, batch.copy("links")
        captures[name + ("_stats" if report else "")] = (values, links)
        summary = {"out": fingerprint(values), "links": fingerprint(links)}
        if spec == NEWTON:
            summary["dirty"] = [initial(links, tail, b, i) for i in range(b)]
            return summary
        for i in range(b):
            p = 3 * i * M
            require(
                links[p + M - 1 : p + M].tobytes() == tail[b + i : b + i + 1].tobytes()
                and links[p : p + M - 1].tobytes()
                == links[p + M + 1 : p + 2 * M].tobytes()
                and links[p + 2 * M : p + 3 * M].tobytes() == bytes(M * 8),
                "terminal or neighbor",
            )
        if report:
            stats = batch.copy("stats")
            captures[name + "_stats"] += (stats,)
            require(all(x.is_integer() for x in stats), "diagnostics")
            summary["counts"] = list(map(int, stats))
    return summary


def initial(links, tail, b, i):
    pos = 3 * i * M
    words = memoryview(links).cast("B").cast("Q")
    require(
        words[pos + M - 1] == memoryview(tail).cast("B").cast("Q")[b + i],
        "Newton terminal",
    )
    dirty = [j + 1 for j in range(M - 1) if words[pos + j] != words[pos + M + j + 1]]
    return [len(dirty), max(dirty, default=0)]


def counts(row, name):
    require(
        len(row) == len(COUNTERS) and all(type(x) is int for x in row),
        "integer counters",
    )
    entry = dict(zip(COUNTERS, row, strict=True))
    k = entry["passes"]
    require(0 <= k <= (3 if name == "sparse" else 0), "number of passes")
    require(all(1 < x < M for x in row[:k]), "early exit")
    require(0 <= row[k] < M and all(x == -1 for x in row[k + 1 : 4]), "unused passes")
    require(name == "direct" or k == 3 or row[k] <= 1, "unfinished parallel work")
    require(sum(row[:k]) == entry["parallel"], "updates")
    require(
        sum((x + 31) // 32 for x in row[:k])
        <= entry["warps"]
        <= sum(min(8, x) for x in row[:k]),
        "active warps",
    )
    require(
        0 <= entry["serial"] <= entry["inspected"] <= entry["left"] < M,
        "serial correction",
    )
    require(
        0 <= entry["prefix"] < M and entry["left"] <= max(0, entry["prefix"] - k),
        "causal direction",
    )
    require(all(row[j + 1] <= row[j] for j in range(k)), "mismatch count increased")
    for u, p in ((row[0], entry["prefix"]), (row[k], entry["left"])):
        require(p >= u and bool(p) == bool(u), "last mismatch")
    require(
        bool(row[k]) == bool(entry["serial"]) and entry["inconsistent"] == 0, "repair"
    )
    return entry


def verify(result, b, expected, approximate):
    require(
        set(result)
        == {"full", "newton", "direct", "sparse", "direct_stats", "sparse_stats"},
        "solver set",
    )
    truth = result["full"]
    require(truth["out"] == expected, "serial oracle")
    prediction = result["newton"]
    require(
        prediction["out"] == approximate and len(prediction["dirty"]) == b,
        "untimed prediction",
    )
    for key, r in result.items():
        if key == "newton":
            continue
        require(
            (r["out"], r["links"]) == (expected, truth["links"]), "bit mismatch: " + key
        )
        require(
            "counts" in r if key.endswith("_stats") else "counts" not in r, "counts"
        )
    width = len(COUNTERS)
    pairs = []
    for name in NAMES:
        xs = result[name + "_stats"]["counts"]
        require(len(xs) == b * width, "batch counters")
        pairs.append(
            [counts(xs[i : i + width], name) for i in range(0, len(xs), width)]
        )
    for left, right, dirty in zip(*pairs, prediction["dirty"], strict=True):
        for i, key in enumerate(("first", "prefix")):
            require(left[key] == right[key] == dirty[i], "Newton boundary prediction")
    return dict(zip(NAMES, pairs, strict=True))


def audit(gpu, rows, tail, captures):
    results = {}
    for spec in (FULL, NEWTON, DIRECT, SPARSE):
        for report in (False, True) if spec.method in NAMES else (False,):
            results[spec.method + ("_stats" if report else "")] = inspect(
                gpu, rows, tail, spec, report, captures
            )
    return results
