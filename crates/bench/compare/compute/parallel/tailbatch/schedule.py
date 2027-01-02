"""Register the assignment without loading a model or touching CUDA."""

import re
import sys
from hashlib import sha256
from itertools import count
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sessions"))
import plan as sessions
from plan import d
from transport import boards

GAME = d.ROOT / "crates/bench/compare/src/othello"
RULES = [GAME / f"{name}.rs" for name in ("board", "select", "state")]
ROUTES = "UDGS"
WIDTH = 33
BUDGET = 128
PANELS = ("AB", "BA", "CD", "DC")
MODELS = d.forward.source.FILES["final.f32"]


def jobs():
    return [
        {"pair": pair, "route": ROUTES[(block + index) % 4]}
        for block, pair in enumerate(PANELS)
        for index in (0, 1, 3, 2)
    ]


def reveal(key):
    d.check(isinstance(key, str) and re.fullmatch("[a-f0-9]{64}", key), "seed format")
    raw = bytes.fromhex(key)
    d.check(d.digest(raw) + "\n" == (HERE / "seed.sha256").read_text(), "commitment")
    return raw


def panel(raw):
    seed = sha256(b"arbolearn/tailbatch/v1\0" + raw).digest()
    roots, seen = [], set()
    for attempt in count():
        root = boards._opening(6, boards._stream(seed, 6, attempt))
        if root is None:
            continue
        keys = boards._keys(root)
        if keys and keys.isdisjoint(seen):
            roots.append(root)
            seen.update(keys)
            if len(roots) == 4 * WIDTH:
                break
    d.check(boards.observations(roots) == seen, "overlapping observations")
    return roots


def weights(folder):
    index = HERE.parent / "endplay/records.sha256"
    filename = "input/final.f32"
    contents = (folder / "final.f32").read_bytes()
    d.check(
        f"{MODELS}  {filename}" in index.read_text().splitlines()
        and d.digest(contents) == MODELS,
        "frozen weights",
    )
    return contents


def sources():
    return d.listing(
        [
            *HERE.glob("*.py"),
            *HERE.glob("*.rs"),
            HERE / "worker.json",
            HERE / "initial.sha256",
            HERE / "amendment.md",
            HERE / "protocol.md",
            HERE / "seed.sha256",
            sessions.HERE / "source.sha256",
            HERE.parent / "transport/boards.py",
            HERE.parent / "resident/transition.py",
            *RULES,
        ]
    )


def identity():
    upstream = sessions.identity()
    saved = d.load(HERE / "worker.json")
    original = d.load(sessions.HERE / "worker.json")
    d.check(
        saved["library"] == original["library"]
        and saved["rlibs"] == original["rlibs"]
        and saved["worker"] == d.sha(HERE / "worker.rs"),
        "library, dependencies or worker changed",
    )
    raw = sources()
    d.check(raw == (HERE / "source.sha256").read_bytes(), "changed study source")
    return {
        "source": d.digest(raw),
        "upstream": upstream,
        "weights": MODELS,
        "assignment": d.digest(d.canonical(jobs())),
    }


def verify(build, claim, fresh):
    import runtime

    runtime.exclusive(claim["before"])
    saved = d.load(HERE / "worker.json")
    d.check(
        claim["fresh"] is fresh
        and claim["environment"] == runtime.ENV
        and claim["timeout"] == runtime.TIMEOUT
        and claim["cpu"][1:] != claim["sensor"][1:]
        and claim["cpu"][0] != claim["sensor"][0]
        and claim["build"] == d.digest(d.canonical(build)),
        "collection settings",
    )
    for k in ("modules", "features", "worker", "library"):
        d.check(build[k] == saved[k], f"changed {k}")
    if not fresh:
        d.check(
            build == saved
            and claim["board"] == d.load(sessions.HOST / "worker.json")["board"]
            and claim["libraries"] == runtime.LIBS,
            "registered environment",
        )
