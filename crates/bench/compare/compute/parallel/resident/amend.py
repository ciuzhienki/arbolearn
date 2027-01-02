"""Verify and reuse the completed audit after the original cross-input check failed."""

import order
import study as s
from study import HERE, ROOT, require


def initial(folder):
    audit = folder / "initial"
    failed = s.read(HERE / "failed.json")
    require(
        failed
        == {
            **s.read(audit / "failed.json"),
            "inventory": order.digest(s.inventory(audit)),
        },
        "initial archive does not match failure receipt",
    )
    require(
        failed["job"] == "audit"
        and failed["exception"] == "ValueError"
        and {p.name for p in audit.iterdir()}
        == {"session.json", "input", "audit", "failed.json"},
        "expected only a completed audit",
    )
    attempt = s.read(HERE / "attempt.json")
    session = s.read(audit / "session.json")
    require(
        attempt == {k: v for k, v in session.items() if k != "keys"}
        and session["source"] == s.sha(HERE / "initial.sha256"),
        "initial registration",
    )
    original = folder / "previous"
    seen = set()
    for row in (HERE / "initial.sha256").read_text().splitlines():
        expected, name = row.split("  ", 1)
        path = ROOT / name
        require(path.is_relative_to(ROOT) and path.resolve() == path, "source path")
        if s.sha(path) != expected:
            require(
                path.parent == HERE
                and path.name
                in {
                    "check.py",
                    "study.py",
                    "review.py",
                    "ratios.py",
                    "capture.py",
                    "test_service.py",
                }
                and s.sha(original / path.name) == expected,
                "changed initial source",
            )
            seen.add(path.name)
    require(seen == {p.name for p in original.iterdir()}, "initial source inventory")
    return session


def same(prior, stamp):
    stable = set(prior) - {"source", "utc_ns", "start"}
    require(
        stable == set(stamp) - {"source", "utc_ns", "start"}
        and all(prior[k] == stamp[k] for k in stable)
        and prior["start"] < stamp["start"]
        and abs((stamp["utc_ns"] - prior["utc_ns"]) - (stamp["start"] - prior["start"]))
        < 1_000_000_000,
        "changed hardware, keys, worker, or environment",
    )


def explain(expected):
    """Reproduce the earlier cross-input rejection without executing old code."""
    seen = {}
    for mode, budget, start, n in expected:
        if mode != "host":
            row = expected[mode, budget, start, n]
            seen.setdefault((budget, n), set()).add(row["workspace_bytes"])
    require(
        {k: len(v) for k, v in seen.items()}
        == {(32, 1): 8, (128, 1): 9, (32, 32): 3, (128, 32): 3},
        "the failed comparison was not reproduced",
    )
