"""Request labels, stage order and bitwise comparisons for the fixed screen."""

from hashlib import sha256
from pathlib import Path

from engine import Spec

HERE = Path(__file__).resolve().parents[1]
LABELS = "913de23af1c3224c911e9ae1f986568bc9659b4c6231a039ca01a75b78172e28"
HORIZONS = (2048, 512, 128)
BATCHES = (1024, 256, 32, 1)
PAGES = range(6)
SPECS = (Spec("full"), Spec("root"), Spec("newton", 8, 4, 2), Spec("jacobi", 64, 6, 2))
WARM = 1
SAMPLES = 5
GROUP = 3


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def labels():
    data = (HERE.parent / "horizons" / "blind.txt").read_bytes()
    require(sha256(data).hexdigest() == LABELS, "label digest")
    return tuple(map(int, data.splitlines()[256:1280]))


def case(page, lane):
    require(page in PAGES and 0 <= lane < 1024, "unknown input")
    i = (lane + 168 * page) % 1024
    family, price = divmod((i + page) % 6, 2)
    return i, family, (4, 64)[price]


def request(panel, page, b):
    lines = [case(page, j) for j in range(b)]
    return "".join(f"{f} {panel[i]} {inv}\n" for i, f, inv in lines).encode("ascii")


def devices():
    for cycle in range(4):
        for slot, offset in enumerate((0, 1, 3, 2)):
            yield cycle, slot, SPECS[(cycle + offset) % 4]


def endpoints(page, cycle, spec):
    kinds = ["resident", "chronological", "host"]
    k = (page + cycle) % len(kinds)
    order = kinds[k:] + kinds[:k]
    for key in order if page < 3 else reversed(order):
        if spec.stride or key != "chronological":
            yield key


def hosts(page, b):
    methods = ["serial", "four"]
    if page % 2:
        methods.reverse()
    for name in methods:
        if b != 1 or name != "four":
            for endpoint in ("native", "packed", "fresh"):
                yield name, endpoint


def prefix(data, b, n):
    """Hash exactly the first n chains of every chronological field."""
    require(b >= n >= 1, "prefix shape")
    view = memoryview(data).cast("B")
    require(len(view) % (8 * b) == 0, "partial row")
    if b == n:
        return sha256(view).hexdigest()
    result = sha256()
    for k in range(0, len(view), 8 * b):
        result.update(view[k : k + 8 * n])
    return result.hexdigest()


def digests(data, b):
    return {str(n): prefix(data, b, n) for n in BATCHES if n <= b}
