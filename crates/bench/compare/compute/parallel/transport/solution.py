"""Run the exact service and audit the ordered answers using a separate label pass."""

import hashlib
import json
import resource
import subprocess
import time
from pathlib import Path
from statistics import median

TRIALS = range(6)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(exe, boards_file, folder):
    exe, folder = Path(exe).resolve(), Path(folder)
    data = Path(boards_file).read_bytes()
    folder.mkdir(parents=True)
    binary = sha(exe.read_bytes())
    jobs = []
    origin = time.monotonic_ns()
    for i in TRIALS:
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.monotonic_ns() - origin
        job = subprocess.run(
            [exe, str(i)], input=data, capture_output=True, timeout=60, check=False
        )
        end = time.monotonic_ns() - origin
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        (folder / f"p{i}.txt").write_bytes(job.stdout)
        require(job.returncode == 0 and not job.stderr, "exact service failed")
        cpu_s = after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime
        jobs.append(
            {
                "start": start,
                "end": end,
                "cpu_ns": round(cpu_s * 1e9),
                "sha256": sha(job.stdout),
            }
        )
    require(binary == sha(exe.read_bytes()), "exact binary changed")
    with (folder / "runtime.json").open("x", encoding="ascii") as out:
        print(
            json.dumps({"binary": binary, "jobs": jobs}, sort_keys=True, indent=2),
            file=out,
        )


def schedule(i):
    for phase in ("first", "warm"):
        for n in [1, 32] if i % 2 == 0 else [32, 1]:
            indices = range(0, 128, 64 if phase == "first" else max(n, 4))
            for start in indices if i % 2 == 0 else reversed(indices):
                yield phase, n, start


def load(folder):
    names = {"runtime.json", *(f"p{i}.txt" for i in TRIALS)}
    require(folder.is_dir(), "missing exact directory")
    paths = list(folder.iterdir())
    require(
        {f.name for f in paths} == names
        and all(f.is_file() and not f.is_symlink() for f in paths),
        "missing or unexpected exact record",
    )
    meta = json.loads((folder / "runtime.json").read_bytes())
    require(
        set(meta) == {"binary", "jobs"}
        and len(meta["binary"]) == 64
        and bytes.fromhex(meta["binary"]).hex() == meta["binary"],
        "exact metadata",
    )
    prev = 0
    for i, job in zip(TRIALS, meta["jobs"], strict=True):
        data = (folder / f"p{i}.txt").read_bytes()
        require(
            set(job) == {"start", "end", "cpu_ns", "sha256"}
            and sha(data) == job["sha256"],
            "exact digest",
        )
        require(
            all(type(job[k]) is int for k in ("start", "end", "cpu_ns"))
            and prev <= job["start"] < job["end"]
            and job["cpu_ns"] > 0,
            "exact process clocks",
        )
        prev = job["end"]
        require(data.endswith(b"\n") and b"\r" not in data, "truncated exact record")
        lines = data.decode("ascii").splitlines()
        require(
            len(lines) == 41 + (129 if i == 5 else 0) and lines[0] == f"P {i}",
            "exact process structure",
        )
        yield lines, job["end"] - job["start"]


def clock(field):
    require(field.isdecimal() and 0 < int(field) < 2**63, "exact time")
    return int(field)


def reference(boards, legal, lines):
    require(len(boards) == len(lines) == 128, "exact label count")
    labels = []
    for i, (board, line) in enumerate(zip(boards, lines, strict=True)):
        own, opp, player, passes = board
        require(
            0 <= own < 2**64
            and 0 <= opp < 2**64
            and not own & opp
            and player in (0, 1)
            and passes == 0
            and (own | opp).bit_count() == (60 if i < 64 else 56),
            "invalid position",
        )
        fields = line.split()
        require(fields[:6] == ["V", str(i), *map(str, board)], "label identity")
        moves = sorted(legal(board))
        require(
            len(set(moves)) == len(moves) >= 2 and 0 <= moves[0] <= moves[-1] < 64,
            "invalid legal moves",
        )
        row = {}
        for a, pair in zip(moves, fields[6:], strict=True):
            slot, score = pair.split(":")
            require(
                slot == str(a) and score in ("-1", "0", "1"), "invalid action label"
            )
            row[a] = int(score)
        labels.append(row)
    return labels


def answer(row):
    best = max(row.values())
    a = next(slot for slot, v in row.items() if v == best)
    tried = list(row).index(a) + 1 if best == 1 else len(row)
    return f"{a}:{best}:{tried}", tried


def check(folder, boards, legal):
    """Return exact labels in input order and one timing row per service, depth, and phase."""
    trials = list(load(Path(folder)))
    last = trials[-1][0]
    require(last[41].split()[:1] == ["L"], "missing label clock")
    _, duration = last[41].split()
    labels = reference(boards, legal, last[42:])
    expected = list(map(answer, labels))
    groups = {}
    for i, (lines, elapsed) in enumerate(trials):
        paid = clock(duration) if i == 5 else 0
        for (phase, n, start), line in zip(schedule(i), lines[1:41], strict=True):
            fields = line.split()
            require(
                fields[:4] == ["Q", phase, str(n), str(start)],
                "unexpected exact request",
            )
            indices = range(start, start + n)
            require(
                fields[5:] == [expected[j][0] for j in indices],
                "wrong exact choice, value or work",
            )
            ns = clock(fields[4])
            paid += ns
            times, ids = groups.setdefault((n, 4 if start < 64 else 8, phase), ([], []))
            times.append(ns)
            ids.extend(indices)
        require(paid <= elapsed, "exact clocks exceed process time")
    rows = []
    for (n, empty, phase), (times, ids) in sorted(groups.items()):
        scores = [max(labels[i].values()) for i in ids]
        count = len(times)
        total = sum(times)
        rows.append(
            {
                "n": n,
                "empty": empty,
                "phase": phase,
                "requests": count,
                "roots": len(ids),
                "unique": len({boards[i] for i in ids}),
                "hits": len(ids),
                "wins": scores.count(1),
                "draws": scores.count(0),
                "losses": scores.count(-1),
                "worst_wdl": min(scores),
                "mean_wdl": sum(scores) / len(ids),
                "actions": sum(expected[i][1] for i in ids),
                "legal": sum(len(labels[i]) for i in ids),
                "total_ns": total,
                "mean_ns": total / count,
                "median_ns": median(times),
                "p95_ns": sorted(times)[(95 * count - 1) // 100],
                "max_ns": max(times),
                "ns_per_root": total / len(ids),
            }
        )
    return labels, rows
