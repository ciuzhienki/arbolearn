"""Two core allowances for exactly the same resident service requests."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "resident"
sys.path.insert(0, str(BASE))
import capture
import check
import order
import review as original
import study as shared
from study import require

__all__ = [
    "BASE",
    "CELLS",
    "HERE",
    "JOBS",
    "build",
    "capture",
    "check",
    "mask",
    "order",
    "original",
    "physical",
    "requests",
    "require",
    "shared",
    "sources",
    "verify",
]

SINGLE_FIRST = (0, 3, 5, 6)
FIRST_CPU = (0, 1, 6, 7)
SINGLES = tuple(range(128, 256, 16))
BATCHES = tuple(range(128, 256, 32))
CELLS = tuple(
    (b, i, n)
    for b in order.BUDGETS
    for n, positions in ((1, SINGLES), (32, BATCHES))
    for i in positions
)
JOBS = ("audit", *(f"part{i}" for i in range(16)))


def mask(name, cpus):
    a, b = cpus
    if name == "audit":
        return [a]
    pair, slot = divmod(JOBS.index(name) - 1, 2)
    if (pair in SINGLE_FIRST) == (slot == 0):
        return [a if pair in FIRST_CPU else b]
    return sorted(cpus)


def requests(name, keys):
    if name == "audit":
        return [order.Request(m, *cell, name) for cell in CELLS for m in order.MODES]
    pair = (JOBS.index(name) - 1) // 2
    key = keys[pair // 4]
    result = []
    for phase in ("warm", "time"):
        cells = [c for c in CELLS if phase == "time" or c[1] == 128]
        for cell in order.permute(key, f"affinity/{pair}/{phase}", cells):
            modes = order.permute(key, f"affinity/{phase}/{cell}", order.MODES)
            for k in order.ROWS[pair % 4]:
                result.append(order.Request(modes[k], *cell, phase))
    return result


def sources():
    prior = shared.sources()
    shared.workload.checked(BASE / "source.sha256", prior)
    paths = {
        *HERE.glob("*.py"),
        HERE / "protocol.md",
        HERE / "analysis.md",
        HERE / "commitments.json",
        BASE / "timing.json",
        BASE / "source.sha256",
    }
    for line in prior.decode().splitlines():
        paths.add(shared.ROOT / line.split("  ", 1)[1])
    return shared.listing(shared.ROOT, paths)


def physical(package_and_core):
    require(
        len(package_and_core) == 3
        and len({tuple(pair) for pair in package_and_core}) == 3
        and all(
            len(pair) == 2 and all(check.natural(x) for x in pair)
            for pair in package_and_core
        ),
        "three distinct package and core identities required",
    )


def build(log):
    """Bind the actual Cargo evidence without storing paths from the build host."""
    selected = [
        r
        for r in map(json.loads, log.read_bytes().splitlines())
        if r.get("package_id", "").endswith("#cubecl-common@0.11.4")
    ]
    cfg = [r["cfgs"] for r in selected if r["reason"] == "build-script-executed"]
    libs = [
        r["features"]
        for r in selected
        if r["reason"] == "compiler-artifact"
        and r["target"]["name"] == "cubecl_common"
        and r["profile"]["opt_level"] == "3"
    ]
    require(
        len(cfg) == len(libs) == 1 and "multi_threading" in cfg[0] and "std" in libs[0],
        "missing optimized CubeCL runtime or thread configuration",
    )
    return {"transcript": shared.sha(log), "cfg": cfg[0], "features": libs[0]}


def verify(keys):
    shared.workload.checked(HERE / "source.sha256", sources())
    lock = shared.read(HERE / "commitments.json")
    require(order.committed(keys) == lock["keys"], "changed order")
    require(lock["inputs"] == shared.bindings(), "changed inputs")
    original = shared.read(BASE / "timing.json")
    require(
        original["library"] == shared.library()
        and original["sources"] == shared.build_sources(),
        "changed worker sources",
    )
    return lock
