"""Run the paired programs from a fresh, minimal Linux AArch64 directory."""

import gzip
import json
import os
import sys
import time
from pathlib import Path

from clock import clear_verified, dump, host, launch, require, sha


def main():
    here = Path(__file__).resolve().parent
    info = json.loads((here / "jobs.json").read_bytes())
    probe = info["mode"] == "probe"
    require(
        sys.argv[1:] == [info["mode"]] and info["mode"] in ("probe", "run"),
        "wrong invocation",
    )
    output = here / "records"
    output.mkdir()
    runner = {
        "host": host(),
        "build": info["build"],
        "source": info["source"],
        "checks": [],
        "jobs": [],
    }
    origin = time.monotonic_ns()
    step = "start"
    try:
        system = runner["host"]
        require(
            (system["architecture"], system["os"], system["nice"])
            == ("aarch64", "Linux", 15),
            "wrong machine or priority",
        )
        for pair in ("ab", "ba"):
            require(
                sha((here / pair).read_bytes()) == info["build"][pair], "binary changed"
            )
            step = f"check-{pair}"
            raw, meta = launch(here, pair, "--check", b"", origin, output)
            require(raw == info["expected"].encode("ascii"), "worker preflight")
            runner["checks"].append(meta)
            clear_verified(output)
        for panel, pair, request in info["jobs"]:
            step = f"{panel}-{pair}"
            mode = "--probe" if probe else "--panel"
            raw, meta = launch(
                here, pair, mode, request.encode("ascii"), origin, output
            )
            if probe:
                require(raw == info["geometry"].encode("ascii"), "preflight geometry")
            else:
                (output / f"{step}.txt.gz").write_bytes(gzip.compress(raw, mtime=0))
            runner["jobs"].append(dict(meta, panel=panel))
            clear_verified(output)
        for pair in ("ab", "ba"):
            require(
                sha((here / pair).read_bytes()) == info["build"][pair], "binary changed"
            )
    except BaseException as exc:
        runner["failure"] = {
            "step": step,
            "reason": type(exc).__name__,
            "elapsed_ns": time.monotonic_ns() - origin,
        }
        dump(output / "incomplete.json", runner)
        raise
    runner["elapsed_ns"] = time.monotonic_ns() - origin
    runner["host"]["load_end"] = os.getloadavg()[0]
    dump(output / "runtime.json", runner)
    print(info["mode"], len(runner["jobs"]), "completed")


if __name__ == "__main__":
    main()
