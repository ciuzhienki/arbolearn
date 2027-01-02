"""Recover the complete schedule, timing intervals and nested quality evidence."""

import hashlib
import json
import re
from pathlib import Path

from plan import (
    BATCHES,
    HERE,
    HORIZONS,
    PAGES,
    SAMPLES,
    WARM,
    devices,
    endpoints,
    hosts,
    labels,
    request,
    require,
)


def stamp(value):
    return type(value) is int and value > 0


def signature(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def ledger(path):
    with path.open(encoding="ascii") as f:
        for line in f:
            require(line.endswith("\n"), "truncated record")
            yield json.loads(line)


def check_device(r, h, b, p, cycle, slot, spec, last):
    require((r["cycle"], r["slot"], r["method"]) == (cycle, slot, spec.method), "order")
    require(r["schedule"] == [spec.stride, spec.rounds, spec.start], "schedule")
    require(tuple(r["shape"]) == spec.shape(h, b), "launch")
    m = r["memory"]
    sizes = spec.sizes(h, b)
    require(
        m["full_bytes"] == 8 * sum(sizes.values())
        and m["resident_bytes"]
        == 8
        * sum(
            size
            for key, size in sizes.items()
            if not spec.stride or key not in {"rows", "out"}
        ),
        "sizes",
    )
    require(
        m["upload_bytes"] == 8 * (10 * h + 3) * b
        and m["download_bytes"] == 8 * sizes["out"],
        "transfer",
    )
    require(
        all(stamp(t) for t in m.values()) and m["allocated"] >= m["full_bytes"],
        "memory",
    )
    require(tuple(r["times"]) == tuple(endpoints(p, cycle, spec)), "phase sequence")
    require(stamp(r["start_ns"]) and last <= r["start_ns"], "allocation order")
    last = r["start_ns"]
    hashes = set()
    for t in r["times"].values():
        require(len(t["wall_ns"]) == SAMPLES and len(t["warm_ns"]) == WARM, "repeats")
        require(
            all(
                map(stamp, t["wall_ns"] + t["warm_ns"] + [t["event_ns"], t["group_ns"]])
            ),
            "duration",
        )
        require(
            last
            <= t["start_ns"]
            <= t["measured_ns"]
            <= t["finish_ns"]
            <= t["events_ns"]
            < t["end_ns"]
            <= r["end_ns"],
            "phase order",
        )
        require(t["end_ns"] - t["events_ns"] == t["group_ns"], "event clock")
        require(
            sum(t["wall_ns"]) <= t["finish_ns"] - t["measured_ns"]
            and sum(t["warm_ns"]) <= t["measured_ns"] - t["start_ns"],
            "wall clock",
        )
        require(
            signature(t["digest"]) and t["digest"] == t["warm_digest"], "cold output"
        )
        hashes.add(t["digest"])
        last = t["end_ns"]
    require(len(hashes) == 1, "endpoint result")
    return hashes.pop()


def check_cpu(r, h, b, method, endpoint):
    require((r["method"], r["endpoint"]) == (method, endpoint), "host order")
    require(stamp(r["wall_ns"]) and signature(r["digest"]), "processor")
    phases = ["first"] + ["warmup"] * WARM + ["sample"] * SAMPLES
    total = 0
    for entry, phase in zip(r["data"], phases, strict=True):
        require(
            entry["engine"] == method
            and entry["endpoint"] == endpoint
            and (int(entry["horizon"]), int(entry["batch"])) == (h, b),
            "processor shape",
        )
        require(entry["phase"] == phase and entry["calls"] == "1", "host sample")
        require(
            int(entry["pairs"]) == h * (b + int(entry["retries"])), "paired evaluations"
        )
        require(
            int(entry["groups"]) == (b // 4 if method == "four" else 0), "vector groups"
        )
        duration = int(entry["elapsed_ns"])
        require(duration > 0, "zero time")
        total += duration
        if phase == "first":
            require(
                sum(
                    int(entry[k + "_ns"])
                    for k in ("allocate", "unpack", "prepare", "solve", "pack")
                )
                == duration,
                "first call",
            )
    require(
        r["wall_ns"] >= total and len({x["check64"] for x in r["data"]}) == 1,
        "host runtime",
    )
    return r["digest"]


def locked():
    path = HERE / "sources.sha256"
    for row in path.read_text().splitlines():
        value, rel = row.split("  ", 1)
        require(hashlib.sha256((HERE / rel).read_bytes()).hexdigest() == value, rel)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code():
    return hashlib.sha256(
        b"\n".join(
            (Path(__file__).with_name(p)).read_bytes()
            for p in ("serial.cu", "blocks.cu", "layout.cu")
        )
    ).hexdigest()


class Ledger:
    def __init__(self):
        self.models = {}
        self.device = {}
        self.host = {}
        self.audits = {}
        self.start = {}
        self.ready = {}
        self.end = {}

    def parse(self, path):
        stream = ledger(path)
        panel = labels()

        def take(kind, point=None):
            r = next(stream, None)
            require(r is not None and r["kind"] == kind, f"incomplete {kind}")
            if point:
                require((r["h"], r["b"], r["page"]) == point, "shape order")
            return r

        self.start = take("start")
        require(self.start["lock"] == locked(), "source signature")
        require(len(self.start["affinity"]) == 1, "affinity")
        self.ready = take("ready")
        require(self.ready["info"]["source"] == code(), "device source")
        last = self.start["start_ns"] + self.ready["wall_ns"]
        for h in HORIZONS:
            for p in PAGES:
                book = {}
                for b in BATCHES:
                    pt = (h, b, p)
                    m = take("model", pt)
                    self.models[pt] = m
                    require(
                        m["request"]
                        == hashlib.sha256(request(panel, p, b)).hexdigest(),
                        "requests",
                    )
                    (c,) = m["data"]
                    require(
                        int(c["pairs"]) == h * b
                        and int(c["bytes"]) == 8 * b * (10 * h + 4),
                        "input sizes",
                    )
                    require(
                        m["wall_ns"]
                        >= int(c["total_ns"])
                        == sum(
                            int(c[k + "_ns"])
                            for k in ("generate_pack", "validate", "write")
                        ),
                        "generation",
                    )
                    hashes = m["inputs"].copy()
                    require(set(hashes) == {"rows", "tail", "initial"}, "input hashes")

                    def answer(name, value, d=hashes):
                        require(d.setdefault(name, value) == value, "repeated digest")

                    for cycle, slot, s in devices():
                        item = take("device", pt)
                        answer(
                            s.method, check_device(item, h, b, p, cycle, slot, s, last)
                        )
                        self.device[*pt, cycle, s.method] = item
                        last = item["end_ns"]

                    def audit(name, point=pt, check=answer):
                        item = take("audit", point)
                        check(name, item["digest"])
                        require(stamp(item["wall_ns"]), "audit duration")
                        self.audits[*point, name] = item

                    if b == BATCHES[0]:
                        for method in ("full", "newton", "jacobi"):
                            audit(method)
                    for method, endpoint in hosts(p, b):
                        item = take("processor", pt)
                        answer(method, check_cpu(item, h, b, method, endpoint))
                        self.host[*pt, method, endpoint] = item
                    if "four" in hashes and hashes["serial"] != hashes["four"]:
                        audit("four")
                    done = take("checked", pt)
                    require(done["digests"] == hashes, "checked page")
                    if b == BATCHES[0]:
                        book = done["prefixes"]
                        require(book.keys() == hashes.keys(), "prefix list")
                        for mapping in book.values():
                            require(
                                list(mapping) == list(map(str, BATCHES))
                                and all(map(signature, mapping.values())),
                                "prefix keys",
                            )
                    else:
                        require(not done["prefixes"], "duplicate prefix list")
                    require(
                        all(book[k][str(b)] == v for k, v in hashes.items()),
                        "nested output",
                    )
        self.end = take("done")
        require(
            self.end["end_ns"] >= last and next(stream, None) is None,
            "unexpected records",
        )
        info = self.end["info"].copy()
        info["functions"] = {}
        require(info == self.ready["info"], "device changed")
        return self
