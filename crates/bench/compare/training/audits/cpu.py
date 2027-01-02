"""Pair optional CPU observations with the original timing blocks."""

from statistics import median

from _timing import p95
from control_metrics import paired_diagnostics

FIELDS = (
    "phase",
    "trial",
    "device",
    "workers",
    "task",
    "method",
    "seed",
    "steps",
    "batch",
    "hidden",
    "op",
    "mode",
    "boundary",
    "peer",
    "sample",
    "isolated",
    "jax_unroll",
    "static",
    "program",
    "comparison",
    "worker",
    "replay",
)


def integer(x, floor=0):
    if type(x) is not int or x < floor:
        raise ValueError("invalid CPU counter")
    return x


def details(sample):
    """Keep absent topology, single-threaded cores and short windows distinct."""
    row = {
        "cpu": None,
        "before_khz": None,
        "after_khz": None,
        "siblings": None,
        "busy_ticks": None,
        "total_ticks": None,
    }
    if sample is None:
        return row
    row["cpu"] = integer(sample["cpu"])
    for field in ("before_khz", "after_khz"):
        if sample[field] is not None:
            row[field] = integer(sample[field], 1)
    peers = sample["siblings"]
    if peers is None:
        return row
    if not isinstance(peers, list):
        raise TypeError("invalid CPU topology")
    row["siblings"] = len(peers)
    seen = {row["cpu"]}
    active = total = 0
    missing = False
    for peer in peers:
        cpu = integer(peer["cpu"])
        if cpu in seen:
            raise ValueError("duplicate CPU")
        seen.add(cpu)
        if peer["active"] is None and peer["total"] is None:
            missing = True
            continue
        used = integer(peer["active"])
        active += used
        total += integer(peer["total"], max(1, used))
    if total and not missing:
        row.update(busy_ticks=active, total_ticks=total)
    return row


def blocks(case, peer, context):
    """Preserve worker order and report both sides even if neither has counters."""
    timings, pairs = paired_diagnostics(case, peer, "conditions")
    base = {key: context[key] for key in FIELDS}
    for i, (blocks, samples) in enumerate(
        zip(zip(*timings, strict=True), zip(*pairs, strict=True), strict=True), 1
    ):
        for name, block, sample in zip(("rust", peer), blocks, samples, strict=True):
            yield (
                base
                | {
                    "block": i,
                    "side": name,
                    "median_ns": median(block),
                    "p95_ns": p95(block),
                }
                | details(sample.get("pinned_cpu"))
            )
