"""Register, stage, and audit a second architecture using the original menu screen."""

import argparse
import inspect
import shutil
import sys
import tempfile
from fractions import Fraction as F
from pathlib import Path
from statistics import median

import positions as pos
from prepare import (
    BOARD,
    FLAGS,
    HERE,
    MENU,
    ROLES,
    ROOT,
    base,
    client,
    digest,
    require,
    tree,
)
from prepare import old as c

sys.path.insert(0, str(MENU))
import capture
import results
import review

old_derive = c.derive
old_sources = (MENU / "source.sha256").read_bytes()


def sources():
    paths = [
        ROOT / line.partition("  ")[2] for line in old_sources.decode().splitlines()
    ]
    require(c.w.listing(ROOT, paths) == old_sources, "changed original inputs")
    paths.extend(BOARD / k for k in ("board.rs", "state.rs", "select.rs"))
    paths.extend(
        HERE / k
        for k in [
            "protocol.md",
            "client.rs",
            "prepare.py",
            "positions.py",
            "runner.py",
            "study.py",
            "test_study.py",
            "commitments.json",
            "probe.tsv",
            "binaries.json",
        ]
    )
    paths.append(MENU / "source.sha256")
    return c.w.listing(ROOT, paths)


def derive(keys):
    c.commitment(keys)
    return old_derive(
        {p: c.sha(b"portable/v1/" + bytes.fromhex(k)) for p, k in keys.items()}
    )


def verify(info):
    require(
        info["roles"] == ROLES
        and info["source"] == c.sha(tree())
        and info["flags"] == FLAGS,
        "wrong target or crate roles",
    )
    require(
        info["images"] == [base.BEFORE, base.AFTER]
        and info["features"] == [base.CORE, list(base.FEATURES)],
        "library inputs",
    )
    require(
        info["client"] == {k: c.sha(v) for k, v in client().items()}, "different worker"
    )
    require(
        info["toolchain"][0].startswith("rustc ")
        and isinstance(info["zig"], str)
        and info["zig"]
        and all(
            not any(ch in label for ch in "/\\\n\r")
            for label in [*info["toolchain"], info["zig"]]
        )
        and set(info["libraries"]) == set(ROLES),
        "compiler identity",
    )
    ids = {info["ab"], info["ba"], info["core"], *info["libraries"].values()}
    require(
        len(ids) == 5
        and all(len(i) == 64 and bytes.fromhex(i).hex() == i for i in ids),
        "binary id",
    )


def inventory(work):
    info = c.load(work / "build.json")
    verify(info)
    for pair in c.ORDERS:
        require(digest(work / pair) == info[pair], "program changed")
    return info


# Bind the original screen to this study's independent input family and build.
c.HERE, c.CODES, c.GRID = HERE, pos.CODES, [(k, b) for k in pos.CODES for b in (2, 32)]
c.request, c.shape, c.derive, c.sources = pos.request, pos.shape, derive, sources
capture.inventory, capture.verify_build = inventory, verify


def fixture():
    cells = [(k, b, seed, 2, 0) for seed in (0, 1, 11, 2**64 - 1) for k, b in c.GRID]
    checks = "".join(
        f"{' '.join(map(str, row))} {c.profile(row[0], row[2])[0]}\n" for row in cells
    )
    return pos.request(cells).decode("ascii"), checks


def helpers():
    # Send only the unchanged clock and input checks the target actually needs.
    code = "import hashlib, json, os, platform, resource, subprocess, time\nfrom pathlib import Path\nimport sys\nc=sys.modules[__name__]\n"
    for func in (
        c.require,
        c.dump,
        c.sha,
        capture.host,
        capture.launch,
        capture.clear_verified,
    ):
        code += "\n" + inspect.getsource(func)
    return code


def host(meta):
    system = meta["host"]
    require(
        (system["architecture"], system["os"], system["nice"])
        == ("aarch64", "Linux", 15),
        "wrong machine or priority",
    )


def proof(info, path):
    data = c.load(path)
    host(data)
    require(
        data["build"] == info and "failure" not in data and data["source"] is None,
        "probe metadata",
    )
    inputs, expected = fixture()
    rows = []
    for pair, check, run in zip(c.ORDERS, data["checks"], data["jobs"], strict=True):
        require(
            check["pair"] == run["pair"] == pair and run["panel"] == "fixture",
            "probe order",
        )
        for entry, request, result in (
            (check, b"", capture.CHECK),
            (run, inputs.encode("ascii"), expected.encode("ascii")),
        ):
            require(
                entry["request"] == c.sha(request) and entry["output"] == c.sha(result),
                "probe mismatch",
            )
        rows.append(
            (
                pair,
                info[pair],
                check["output"],
                run["request"],
                run["output"],
                digest(path),
            )
        )
    return results.table("order binary check request output runtime", rows)


def packet(work, dst, mode, keys, report):
    dst.mkdir()
    info = inventory(work)
    job = {
        "mode": "probe" if mode == "probe" else "run",
        "build": info,
        "expected": capture.CHECK.decode("ascii"),
    }
    if mode == "probe":
        data, job["geometry"] = fixture()
        job["jobs"] = [("fixture", order, data) for order in c.ORDERS]
        job["source"] = None
    else:
        c.checked(HERE / "source.sha256", sources())
        data = c.load(keys if mode == "begin" else HERE / "reveals.json")
        require(c.commitment(data) == c.load(HERE / "commitments.json"), "panel keys")
        job["source"] = digest(HERE / "source.sha256")
        job["jobs"] = [
            (p, o, c.request(cells).decode("ascii"))
            for (p, o), cells in derive(data).items()
        ]
        probe = proof(info, report)
        if mode == "begin":
            c.checked(HERE / "probe.tsv", probe)
            require(info == c.load(HERE / "binaries.json"), "binary mismatch")
            capture.unused(
                [HERE / "started.json", HERE / "reveals.json", HERE / "records.sha256"]
            )
            c.dump(HERE / "started.json", capture.stamp())
    for order in c.ORDERS:
        shutil.copy(work / order, dst / order)
    shutil.copy(HERE / "runner.py", dst / "runner.py")
    (dst / "clock.py").write_text(helpers())
    c.dump(dst / "jobs.json", job)
    (dst / "packet.sha256").write_bytes(c.w.listing(dst, dst.iterdir()))


def diagnostics(rows):
    samples = {}
    for row in rows.decode().splitlines()[1:]:
        menu, b, p, _, fa, fb, wa, wb, *_ = row.split()
        samples.setdefault((menu, int(b), p), []).append(
            tuple(map(int, (fa, fb, wa, wb)))
        )
    values = []
    for case in c.GRID:
        paired = []
        for p in c.PANELS:
            first, second = samples[*case, p]
            a, b, x, y = (i + j for i, j in zip(first, second, strict=True))
            paired.append((F(b, a), F(a - b, 2), F(x - y, 16)))
        values.append((*case, *(median(v) for v in zip(*paired, strict=True))))
    return results.table(
        "menu budget first_sum_ratio first_saved_ns warm_saved_ns", values
    )


def audit(folder, fresh=False):
    tables = review.review(folder, fresh)
    host(c.load(folder / "runtime.json"))
    tables["sensitivity.tsv"] = diagnostics(tables["process.tsv"])
    qualified = {
        (r[0], int(r[1]))
        for line in tables["cases.tsv"].decode().splitlines()[1:]
        if (r := line.split())[-1] == "1"
    }
    totals = tables["decision.tsv"].splitlines()[1].split()
    stable = int(totals[0] == totals[1])
    passed = int(totals[8])
    primary = int(("su", 2) in qualified)
    tables["confirmation.tsv"] = results.table(
        "resolved screen distinct_low eligible",
        [(stable, passed, primary, passed * primary)],
    )
    return tables


def finish(folder, key_file):
    """Run the complete archive review before publishing any key or digest."""
    keys = c.load(key_file)
    require(c.commitment(keys) == c.load(HERE / "commitments.json"), "wrong keys")
    require(c.load(HERE / "started.json") == capture.stamp(), "wrong launch")
    publications = ["reveals.json", "records.sha256"]
    capture.unused([HERE / k for k in publications])
    with tempfile.TemporaryDirectory(dir=key_file.parent) as tmp:
        private = Path(tmp)
        for k in ("source.sha256", "commitments.json", "binaries.json", "started.json"):
            shutil.copy(HERE / k, private / k)
        c.dump(private / "reveals.json", keys)
        (private / "records.sha256").write_bytes(c.w.listing(folder, folder.iterdir()))
        # The original reviewer reads the registration and reveal from one directory.
        c.HERE = private
        try:
            tables = audit(folder)
        finally:
            c.HERE = HERE
        capture.unused([HERE / k for k in tables])
        for k in publications:
            with (HERE / k).open("xb") as f:
                f.write((private / k).read_bytes())
        return tables


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    acts = cli.add_subparsers(dest="mode", required=True)
    for name in ("probe", "begin", "fresh"):
        cmd = acts.add_parser(name)
        cmd.add_argument("work", type=Path)
        cmd.add_argument("dst", type=Path)
        if name != "probe":
            cmd.add_argument("report", type=Path)
        if name == "begin":
            cmd.add_argument("keys", type=Path)
    freeze = acts.add_parser("freeze")
    freeze.add_argument("work", type=Path)
    freeze.add_argument("report", type=Path)
    freeze.add_argument("keys", type=Path)
    finish = acts.add_parser("finish")
    finish.add_argument("folder", type=Path)
    finish.add_argument("keys", type=Path)
    check = acts.add_parser("review")
    check.add_argument("folder", type=Path)
    check.add_argument("--fresh", type=Path)
    a = cli.parse_args()
    if a.mode == "freeze":
        probe = proof(inventory(a.work), a.report)
        capture.unused([a.keys, HERE / "source.sha256", HERE / "probe.tsv"])
        with (HERE / "probe.tsv").open("xb") as f:
            f.write(probe)
        return capture.freeze(a.keys, a.work)
    if a.mode in ("probe", "begin", "fresh"):
        return packet(
            a.work, a.dst, a.mode, getattr(a, "keys", None), getattr(a, "report", None)
        )
    fresh = getattr(a, "fresh", None)
    tables = (
        finish(a.folder, a.keys) if a.mode == "finish" else audit(a.folder, bool(fresh))
    )
    if fresh:
        fresh.mkdir()
    for k, v in tables.items():
        if a.mode == "finish" or fresh:
            with ((fresh or HERE) / k).open("xb") as stream:
                stream.write(v)
        else:
            c.checked(HERE / k, v)
    print(tables["confirmation.tsv"].decode().strip())


if __name__ == "__main__":
    main()
