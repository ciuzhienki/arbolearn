"""Panel, method, and trial order definitions for the frontier study."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE.parent))
from oracle import Stream

sys.path.pop(0)
PANELS = {"dev": 256, "validation": 256, "blind-a": 1024, "blind-b": 1024}
BLIND = ("blind-a", "blind-b")
CASES = tuple((t, c) for t in ("route", "queue") for c in (2048, 8192))
BUDGETS = (32, 64)
WIDTHS = (*range(2, 17), 20, 24, 32)
SEARCH = [f"{s}{k}" for s in ("n", "l") for k in (2, 4, 8, 16, 32)]
FIXED = [f"{s}{k}" for s in ("f", "e") for k in WIDTHS]
FAMILIES = {
    "Fixed": FIXED,
    "Refill": ["r" + code for code in FIXED],
    "Prior": ["g1", "g2", "g3", "g4", "g5", "g6", "m50", "m75", "m90"],
    "Native": SEARCH,
    "Read": SEARCH,
}
CONTROLS = {
    "Admission": ("Fixed", "Refill", "Prior"),
    "Planning": ("Native", "Read", "Play", "Zero"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprints(folder, names):
    return "".join(
        f"{digest((folder / name).read_bytes())}  {name}\n" for name in sorted(names)
    )


def check_manifest(folder, path):
    text = path.read_text()
    names = [line.split("  ", 1)[1] for line in text.splitlines()]
    require(names and fingerprints(folder, names) == text, f"bad manifest {path.name}")


def salts(path, panels=PANELS):
    # Private stage files are read one at a time. Only the post-study reveal is bundled.
    if path.is_dir():
        data = {p: (path / f"{p}.txt").read_text() for p in panels}
    else:
        bundled = json.loads(path.read_text())
        require(set(bundled) == set(PANELS), "incomplete reveal")
        data = {p: bundled[p] for p in panels}
    locked = json.loads((HERE / "commitments.json").read_text())
    require(len(set(data.values())) == len(data), "salt mismatch")
    require(
        set(locked) == set(PANELS)
        and all(digest(v.encode("ascii")) == locked[k] for k, v in data.items()),
        "commitments",
    )
    all_seeds = [x[-1] for p in panels for x in worlds(p, data)]
    require(len(set(all_seeds)) == len(all_seeds), "reused seed")
    return data


def worlds(panel, keys):
    result = []
    for task, cap in CASES:
        for index in range(PANELS[panel]):
            key = f"frontier:{panel}:{keys[panel]}:{task}:{cap}:{index}"
            result.append((task, cap, index, int(digest(key.encode())[:16], 16)))
    return sorted(result, key=lambda x: digest(f"order:{x[-1]}".encode()))


def methods(task, cap, b, winners):
    selected = {k: winners[task, cap, b, k] for k in FAMILIES}
    return {
        "Dynamic": "d",
        "Bound": "b",
        "Forecast": "p",
        **({"Double": "q"} if task == "queue" else {}),
        "Play": "play",
        "Zero": "z",
        **selected,
    }


def plans(panel, case, choices):
    task, cap, _, seed = case
    trials = []
    for b in BUDGETS:
        if panel in BLIND:
            codes = methods(task, cap, b, choices).values()
        else:
            codes = [
                code
                for family, grid in FAMILIES.items()
                for code in (grid if panel == "dev" else choices[task, cap, b, family])
            ]
        trials.extend((b, code) for code in sorted(set(codes)))
    Stream(seed ^ 0x94D049BB133111EB).shuffle(trials)
    return trials


def job(panel, case, choices):
    task, cap, _, seed = case
    return f"{task} {cap} {seed} " + " ".join(
        f"{b}:{m}" for b, m in plans(panel, case, choices)
    )


def table(header, rows):
    def fmt(value):
        if isinstance(value, float):
            return f"{value:.9g}"
        return str(int(value)) if isinstance(value, bool) else str(value)

    names = header.split()
    data = [names, *rows]
    require(all(len(r) == len(names) for r in data), "summary schema")
    return "".join("\t".join(map(fmt, row)) + "\n" for row in data)
