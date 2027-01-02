"""One public request schedule for both arithmetic modes. No hardware calls."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOST = HERE.parent / "hostgraph"
sys.path.insert(0, str(HOST))
import design as d

FIXED = ("one32", "many32", "one128", "many128")
ALT = "alternating"
ROUTES = ("direct", "eager", "graph", "single")
PREFIXES = (1, 2, 4, 8, 16, 32, 64, 128)


def order(restart, case):
    if case == ALT:
        return [(v + restart) % 4 for v in (0, 1, 3, 2)]
    return d.ORDERS[(restart + FIXED.index(case)) % 6]


def requests(restart, case):
    count = 32 if case.endswith("32") else 128

    def permute(label, n):
        def rank(k):
            key = f"sessions/1/{restart}/{case}/{label}/{k}"
            return d.digest(key.encode("ascii"))

        return sorted(range(n), key=rank)

    small = iter(permute("small", 256))

    # Every eight large requests cover the panel, each board at a stable
    # row within its batch. The other rows change across cycles.
    def batches():
        for group in range(count // 8):
            columns = [permute(f"{group}/{j}", 8) for j in range(32)]
            for i in range(8):
                yield [32 * column[i] + j for j, column in enumerate(columns)]

    large = iter(batches())
    for i in range(count):
        one = (i + restart // 4) % 2 == 0 if case == ALT else case.startswith("one")
        yield [next(small)] if one else next(large)


def cases(restart):
    names = [*FIXED, ALT] if restart < 6 else [ALT]
    if len(names) > 1:
        names = names[restart % 5 :] + names[: restart % 5]
    return [
        {
            "name": key,
            "order": order(restart, key),
            "requests": list(requests(restart, key)),
        }
        for key in names
    ]


def jobs():
    return [
        {"math": mode, "restart": i, "cases": [case]}
        for i in range(8)
        for case in cases(i)
        for mode in (d.MATH if i % 2 == 0 else d.MATH[::-1])
    ]


def sources():
    return d.listing(
        [
            *HERE.glob("*.py"),
            HERE / "worker.rs",
            HERE / "worker.json",
            HERE / "protocol.md",
            HERE / "initial.sha256",
            HERE / "amendment.md",
            HOST / "source.sha256",
        ]
    )


def identity():
    host, worker = d.identity()
    frozen = d.load(HERE / "worker.json")
    d.check(
        frozen["library"] == worker["library"]
        and frozen["worker"] == d.sha(HERE / "worker.rs"),
        "wrong library or session source",
    )
    data = sources()
    d.check(data == (HERE / "source.sha256").read_bytes(), "changed sessions inventory")
    return {
        "source": d.digest(data),
        "hostgraph": host,
        "plan": d.digest(d.canonical(jobs())),
        "panel": worker["features_sha256"],
    }


def verify(build, claim, fresh):
    import runtime

    d.check(claim["fresh"] is fresh, "wrong review mode")
    runtime.exclusive(claim["before"])
    d.check(
        claim["environment"] == runtime.ENV and claim["timeout"] == runtime.TIMEOUT,
        "execution controls",
    )
    d.check(claim["build"] == d.digest(d.canonical(build)), "changed build receipt")
    registered = d.load(HERE / "worker.json")
    for key in ("library", "worker", "features", "modules"):
        d.check(build[key] == registered[key], "program or features changed")
    if not fresh:
        d.check(
            build == registered
            and claim["board"] == d.load(HOST / "worker.json")["board"]
            and claim["libraries"] == runtime.LIBS,
            "wrong registered hardware or worker",
        )
    d.check(
        claim["cpu"][1:] != claim["sensor"][1:]
        and claim["cpu"][0] != claim["sensor"][0],
        "CPU placement",
    )
