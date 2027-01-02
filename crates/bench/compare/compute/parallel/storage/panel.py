"""Address simulator input streams without consulting reference labels."""

import gzip
import json
import platform
import resource
import subprocess
import time
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
STAGES = {"development": 32, "validation": 8473}
CELLS = {f"{w}-{m}": (w, m) for w in (8, 32) for m in ("ordered", "scrambled")}
UCT = ("UCT8", "UCT32", "UCT128", "UCT512")
BASE = ("Independent", "XDD", "Separate")
MIXED = ("Shared", "Latin", "Pairs")
PRIMARY = (*BASE, "Shared", "Latin", "Array", "T16", "Twin", *UCT)
SECONDARY = (*BASE, "T16", *UCT)
METHODS = (*PRIMARY, "Pairs")
DEVELOP = {cell: METHODS for cell in CELLS}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(item):
    return (
        json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sha(data):
    return sha256(data).hexdigest()


def listing(root, paths):
    return "".join(
        f"{sha(p.read_bytes())}  {p.relative_to(root)}\n" for p in sorted(paths)
    ).encode()


def source_lock():
    paths = [
        HERE / name for name in ("protocol.md", "inference.md", "commitments.json")
    ]
    paths.extend(HERE.glob("*.py"))
    paths.extend(HERE.glob("*.rs"))
    paths.extend(ROOT.glob("src/**/*.rs"))
    paths.extend(
        (HERE.parent / name).resolve()
        for name in (
            "segments/build.py",
            "../width/defaults/method.rs",
            "../width/redraw/redraw.rs",
            "../width/redraw/build.py",
            "../width/prediction/build.py",
        )
    )
    return listing(ROOT, paths)


def checked(stage, text):
    salt = bytes.fromhex(text)
    saved = json.loads((HERE / "commitments.json").read_bytes())
    require(
        stage in STAGES
        and len(salt) == 16
        and len(set(saved.values())) == 4
        and saved[stage] == sha(salt),
        "invalid panel key",
    )
    return salt


class Case(NamedTuple):
    index: int
    cell: str
    q: int
    state: tuple
    order: tuple
    planner: int
    layout: int
    names: tuple

    def command(self):
        width, mode = CELLS[self.cell]
        fields = (
            *self.state,
            width,
            self.q,
            int(mode == "scrambled"),
            self.layout,
            self.planner,
            *self.order,
            *self.names,
        )
        return " ".join(map(str, fields)) + "\n"


def blocks(stage, salt, active, schedule=None):
    if stage == "validation":
        if schedule is None:
            schedule = json.loads((HERE / "freeze.json").read_bytes())["repeats"]
        require(
            len(schedule) == 2048 and all(1 <= r <= 14 for r in schedule),
            "invalid repeat counts",
        )
        roots = [i for i, n in enumerate(schedule) for _ in range(n)]
        require(len(roots) == STAGES[stage], "invalid plan length")
    used = set()
    for index in range(STAGES[stage]):
        prefix = salt + index.to_bytes(4, "big")

        def key(name, prefix=prefix):
            return int.from_bytes(sha256(prefix + name.encode()).digest()[:8], "big")

        j = roots[index] if stage == "validation" else key("root") % 2048
        streams = {key("planner"), key("layout")}
        require(len(streams) == 2 and not streams & used, "reused key")
        used.update(streams)
        state = (6 * (j // 512), j // 16 % 32, j // 2 % 8, j % 2)
        order = tuple(sorted(range(8), key=lambda i: key(f"tie{i}")))
        for cell in CELLS:
            if cell not in active:
                continue
            for q in (1, 4):
                names = tuple(
                    sorted(active[cell], key=lambda m, tag=f"{cell}/{q}/": key(tag + m))
                )
                yield Case(
                    index, cell, q, state, order, key("planner"), key("layout"), names
                )


def direct(state):
    t, b, g, w = state
    load = 3 if t < 6 else 5 if t in (6, 7, 8, 17, 18, 19, 20, 21) else 4
    desired = load + w + max(-2, min(2, (12 - b) // 4))
    return min(g + 1, 7, max(g - 1, 0, desired))


def collect(worker, folder, stage, key, active, seal, selection=None):
    salt = checked(stage, key)
    folder.mkdir(exist_ok=True)
    path = folder / f"{stage}.jsonl.gz"
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0, c0 = time.monotonic_ns(), time.process_time_ns()
    with (
        path.open("xb") as raw,
        gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6
        ) as dest,
        subprocess.Popen(
            [worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as proc,
    ):
        for case in blocks(stage, salt, active):
            proc.stdin.write(case.command())
            proc.stdin.flush()
            rows = []
            for name in case.names:
                method, *fields = proc.stdout.readline().split()
                require(method == name, "out of order")
                rows.append([method, *map(int, fields)])
            dest.write(encode((case, direct(case.state), rows)))
        proc.stdin.close()
        require(not proc.stdout.read() and proc.wait() == 0, "worker failed")
    elapsed, cpu = time.monotonic_ns() - t0, time.process_time_ns() - c0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    used = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    meta = {
        "stage": stage,
        "sha256": sha(path.read_bytes()),
        "worker": sha(worker.read_bytes()),
        "freeze": seal,
        "selection": selection,
        "elapsed_ns": elapsed,
        "cpu_ns": cpu,
        "worker_ns": round(used * 1e9),
        "rss_kib": after.ru_maxrss,
        "system": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
    }
    with (folder / f"{stage}.json").open("xb") as out:
        out.write(encode(meta))


class Play(NamedTuple):
    action: int
    ns: int
    calls: int
    policies: int
    words: int
    failures: int
    spikes: int
    hits: int
    early: int
    nodes: int
    traversals: int
    visits: tuple
    sums: tuple


class Decision(NamedTuple):
    case: Case
    results: dict


def parse(case, name, data):
    w = CELLS[case.cell][0]
    require(len(data) == 27 and all(type(v) is int for v in data), "play shape")
    p = Play(*data[:11], tuple(data[11:19]), tuple(data[19:]))
    require(
        p.action in case.order
        and p.ns > 0
        and p.calls == 192 * w
        and p.policies == 184 * w
        and 0
        <= p.hits
        <= min(p.failures, p.spikes)
        <= max(p.failures, p.spikes)
        <= p.calls
        and 0 <= p.early <= min(8 * w, p.spikes)
        and min(p.visits) > 0
        and sum(p.visits) == 8 * w
        and all(
            -93 * n <= s <= 26000 * n for s, n in zip(p.sums, p.visits, strict=True)
        ),
        "budget or exposure",
    )
    if name in ("T16", "Twin", *UCT):
        slot = case.order.index(p.action)
        require(
            (p.visits[slot], -p.sums[slot])
            == max(zip(p.visits, [-s for s in p.sums], strict=True)),
            "tree recommendation",
        )
    if name in ("T16", "Twin"):
        require(
            p.nodes == 8 * w + 1
            and p.traversals == sum(n * (n + 1) // 2 for n in p.visits),
            "halving tree",
        )
    elif name in UCT:
        require(p.nodes == 1 and p.traversals == 8 * w, "sampled tree")
    else:
        slot = p.sums.index(min(p.sums))
        require(
            p.visits == (w,) * 8
            and (p.nodes, p.traversals) == (0, 0)
            and p.action == case.order[slot],
            "flat recommendation",
        )
    if name in ("Latin", "Array"):
        require(p.words >= 48 * w, "stratification")
    else:
        tapes = {"Separate": 4 * w, "Shared": w, "Pairs": w // 2, "Twin": max(p.visits)}
        require(p.words == 48 * tapes.get(name, 8 * w), "random inputs")
    return p


def read(folder, stage, key, active, seal, worker, selection=None):
    salt = checked(stage, key)
    path = folder / f"{stage}.jsonl.gz"
    raw = (folder / f"{stage}.json").read_bytes()
    meta = json.loads(raw)
    require(
        encode(meta) == raw
        and meta["stage"] == stage
        and meta["sha256"] == sha(path.read_bytes())
        and meta["worker"] == worker
        and meta["freeze"] == seal
        and meta["selection"] == selection
        and all(
            type(meta[k]) is int and meta[k] > 0
            for k in ("elapsed_ns", "cpu_ns", "worker_ns", "rss_kib")
        ),
        "collection header",
    )
    trials = []
    digest = sha256()
    with gzip.open(path, "rb") as f:
        for line, case in zip(f, blocks(stage, salt, active), strict=True):
            observed, a, rows = json.loads(line)
            require(
                encode((case, direct(case.state), rows)) == line
                and len(rows) == len(case.names),
                "case mismatch",
            )
            plays = {"Direct": Play(a, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, (), ())}
            for (name, *values), m in zip(rows, case.names, strict=True):
                require(name == m, "method mismatch")
                plays[name] = parse(case, name, values)
            digest.update(
                encode((observed, {m: p._replace(ns=0) for m, p in plays.items()}))
            )
            trials.append(Decision(case, plays))
    require(trials, "empty panel")
    return trials, meta, digest.hexdigest()
