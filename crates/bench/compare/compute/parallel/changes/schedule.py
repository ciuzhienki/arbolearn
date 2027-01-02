"""Two disjoint stage schedules and an isolated build with the prior compiler flags."""

import importlib
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
PRICING = HERE.parent / "pricing"
sys.path.insert(0, str(PRICING))
try:
    base = importlib.import_module("plan")
finally:
    sys.path.pop(0)
require = base.require
LOCK = HERE / "lock.json"
METHODS = ("scan", "blocks", "rows", "changes")
TASKS = ("match", "bottleneck")
CONTRACTS = ("three", "max")
FEEDS = ("single", "dense", "same", "cluster", "several")
DEV = "d64071bf8a219c03"
SHAPES = {"dev": (13, 65), "a": (512, 256), "b": (2048, 65)}


class Job(NamedTuple):
    seed: str
    n: int
    w: int
    task: str
    feed: str
    contract: str
    method: str

    def command(self, exe):
        return [exe, *map(str, self)]

    @property
    def reference(self):
        return self._replace(method="oracle", contract="three")

    @property
    def reply(self):
        return self.n * (20 if self.contract == "three" else 2)

    @property
    def size(self):
        return 13 * self.n * self.w + 11 * self.reply


def jobs(stage):
    output = []
    n, w = SHAPES[stage]
    feeds = FEEDS[:2] if stage == "a" else FEEDS
    roles = [(r, m) for r in CONTRACTS for m in METHODS]
    for i in range(1 if stage == "dev" else 3):
        seed = (
            DEV
            if stage == "dev"
            else base.sha(f"arbolearn/changes/v1/{stage}/{i}".encode())[:16]
        )
        for t, task in enumerate(TASKS):
            for f, feed in enumerate(feeds):
                ref = Job(seed, n, w, task, feed, "three", "oracle")
                output.append(ref)
                k = (2 * i + t + f) % 8
                order = roles[k:] + roles[:k]
                if i % 2:
                    order.reverse()
                output.extend(ref._replace(contract=r, method=m) for r, m in order)
    return output


def sources(portable=False):
    inventory = HERE / "source.sha256"
    needed = {
        "measure.py",
        "audit.py",
        "schedule.py",
        *("../pricing/" + f for f in base.PORTABLE),
    }
    seen = set()
    for line in inventory.read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(
            re.fullmatch("[0-9a-f]{64}", digest)
            and (
                re.fullmatch(r"[a-z_]+[.](rs|py)", name)
                or name in needed
                or name in ("protocol.md", "design.sha256")
            )
            and name not in seen,
            "source listing",
        )
        if name in needed or not portable:
            require(base.fingerprint(HERE / name) == digest, "source drift")
        seen.add(name)
    require(needed <= seen, "incomplete runner")
    if not portable:
        entries = {p.name for p in HERE.iterdir() if p.suffix in (".rs", ".py")}
        require(
            seen == entries | needed | {"protocol.md", "design.sha256"},
            "incomplete inventory",
        )

    return base.fingerprint(inventory)


def stage_digest():
    lines = {}
    for line in (HERE / "source.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name.endswith(".rs") or name.startswith("../pricing/"):
            lines[Path(name).name] = digest
    text = "".join(f"{lines[name]}  {name}\n" for name in sorted(lines))
    return base.sha(text.encode())


def check_vectors(path):
    """Check the expected assembly layout for this compiler before manual loop review."""
    sections = re.split(r"(?m)^\s*[.]section\s+[.]text[.]", path.read_text())[1:]
    for mode, loss in (("1", "uabd"), ("0", "umax")):
        for method, ops in (("dispatch", ("uminv",)), ("blocks", ("ushl", "mla"))):
            symbol = method + "Kb" + mode + "_"
            functions = [s for s in sections if symbol in s.split(",", 1)[0]]
            require(len(functions) == 1, "unknown vector function layout")
            body = functions[0]
            require(
                re.search(r"(?m)^\s*" + loss + r"\s+v[0-9]+[.](8b|16b)", body)
                and all(re.search(r"(?m)^\s*" + op + r"\s+[bv]", body) for op in ops),
                "missing vector instructions",
            )
    return base.fingerprint(path)


def build(work, arch):
    registration = sources()
    stage = work / "stage"
    work.mkdir()
    stage.mkdir()
    for p in [*HERE.glob("*.rs"), *(PRICING / f for f in base.PORTABLE)]:
        shutil.copyfile(p, stage / p.name)
    listing = "".join(
        f"{base.fingerprint(p)}  {p.name}\n" for p in sorted(stage.iterdir())
    )
    (stage / "source.sha256").write_text(listing)
    subprocess.run(
        [
            sys.executable,
            "-BS",
            stage / "capture.py",
            "build",
            "--work",
            work / "bin",
            "--arch",
            arch,
        ],
        check=True,
    )
    info = base.load(work / "bin" / "build.json")
    require(
        sources() == registration and info["sources"] == base.sha(listing.encode()),
        "build changed",
    )
    base.save(work / "identity.json", {"sources": registration, "worker": info})


def identity(work, dev, portable=False):
    book = base.load(work / "identity.json")
    worker = book["worker"]
    require(
        book["sources"] == sources(portable)
        and worker["binary"] == base.fingerprint(work / "bin" / "worker")
        and worker["sources"] == stage_digest()
        and worker["flags"] == base.flags(worker["machine"]),
        "changed build",
    )
    if not dev:
        require(worker["machine"] == "aarch64", "Arm campaign required")
    stages = ["dev"] if dev else ["a", "b"]
    streams = {s: jobs(s) for s in stages}
    seeds = {j.seed for v in streams.values() for j in v}
    require(
        (seeds == {DEV} if dev else len(seeds) == 6 and DEV not in seeds),
        "seed collision",
    )
    return {
        **book,
        "sequence": {s: base.sha(base.dump(v).encode()) for s, v in streams.items()},
    }


def cpu_model(cpu, text):
    fields = {}
    active = False
    for row in text.splitlines():
        key, _, value = row.partition(":")
        if key.strip() == "processor":
            active = value.strip() == str(cpu)
        elif active:
            fields[key.strip()] = value.strip()
    model = fields.get("CPU part", fields.get("model name"))
    require(model, "missing CPU model")
    return model


def machine(cpu):
    return {
        "machine": platform.machine(),
        "model": cpu_model(cpu, Path("/proc/cpuinfo").read_text()),
        "python": platform.python_version(),
    }
