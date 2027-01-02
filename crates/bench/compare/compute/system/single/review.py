# usage: python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]
"""Verify the same-input single-update diagnosis and regenerate its summaries."""

import argparse
import json
import lzma
import re
import sys
from collections import Counter
from pathlib import Path
from struct import unpack

import arithmetic
import build
import screen

sys.path.insert(1, str(build.prior.HERE))
import model
import panel
from model import require
from window.review import render

HERE = Path(__file__).resolve().parent
USAGE = "python3 -BS review.py --records DIR [--sources] [--export NEW_DIR]"
NAMES = ("restart", "suffix", "guard", "pad", "whole")
SIZES = (1, 2, 4, 9, 10, 12, 13)
COUNTS = {
    "hidden": 508,
    "predictions": 4,
    "targets": 4,
    "gradient": 2418,
    "first": 2418,
    "second": 2418,
    "weights": 2418,
}


def settings(arch, meta, payload, ids):
    panel.fields(meta, "build python libc records tests threads")
    cfg = meta["build"]
    panel.fields(
        cfg, "arch binary cargo compiler_trace cross flags rustc source zig study seeds"
    )
    target = arch + "-unknown-linux-gnu" + (".2.31" if arch == "x86_64" else "")
    for key in ("binary", "compiler_trace"):
        panel.sha(cfg[key])
    versions = {k: cfg[k] for k in ("cargo", "rustc", "cross", "zig")}
    require(
        cfg["arch"] == arch
        and cfg["flags"] == [*panel.FLAGS, target]
        and cfg["source"] == (build.prior.HERE / "base.sha256").read_text().split()[0]
        and cfg["study"] == build.prior.sha(ids)
        and cfg["seeds"] == panel.digest(HERE / "seeds.txt")
        and meta["records"] == build.prior.sha(payload)
        and meta["tests"] == 2
        and meta["threads"] == 1
        and all(re.fullmatch(r"[A-Za-z0-9 ()+._-]+", v) for v in versions.values())
        and re.fullmatch(r"3\.1[1-5]\.\d+", meta["python"])
        and re.fullmatch(r"glibc [0-9]+\.[0-9]+", meta["libc"]),
        "deployment identity",
    )
    return versions


def inputs(seed):
    checksum, rows = model.replay(seed, "mix")
    whole = set.union(*(v for _, v, _ in rows[:32]))
    suffix = rows[31][1]
    span, _ = model.choose(rows, 0, "pair", ())
    require(
        rows[0][0] == 4 and len(whole) > 1 and span == 32 and len(suffix) in (1, 2),
        "case selection",
    )
    current = list(model.batches(seed, "mix"))[31][0][0]
    data = model.features(seed)[0][current]
    return checksum, list(unpack("<13I", data)), len(whole), len(suffix)


def difference(left, right):
    return sum(a != b for a, b in zip(left, right, strict=True))


def projection(record, key, counts):
    item = record[key[-1]]
    panel.fields(item, "witness results")
    probe = item["witness"]
    if probe is not None:
        panel.fields(probe, "column matrix bias fused split")
        require(
            type(probe["column"]) is int and 0 <= probe["column"] < 127,
            "witness column",
        )
        arithmetic.number(probe["fused"])
        arithmetic.number(probe["split"])
        arithmetic.example({"input": record["input"], **probe})
    base = item["results"][2]
    # Only one column records its bias. Check the rest for deterministic ReLU.
    observed = {}
    for n, r in zip(SIZES, item["results"], strict=True):
        panel.fields(r, "rows raw hidden")
        require(type(r["rows"]) is int and r["rows"] == n, "projection shape")
        for name in ("raw", "hidden"):
            require(len(r[name]) == 127, "projection length")
            for v in r[name]:
                require(
                    type(v) is int and 0 <= v < 2**32 and (v >> 23 & 255) < 255,
                    "projection word",
                )
        for index, (raw, hidden) in enumerate(zip(r["raw"], r["hidden"], strict=True)):
            require(
                hidden < 1 << 31
                and observed.setdefault((index, raw), hidden) == hidden,
                "inconsistent activation",
            )
        stat = counts.setdefault((*key, n), Counter())
        stat["cases"] += 1
        for k in ("raw", "hidden"):
            delta = difference(r[k], base[k])
            stat[k] += int(delta > 0)
            stat[k + "_coordinates"] += delta
        if probe is None:
            stat["missing"] += 1
            continue
        j = probe["column"]
        word = r["raw"][j]
        label = (
            "fused"
            if word == probe["fused"]
            else "split"
            if word == probe["split"]
            else "other"
        )
        stat[label] += 1
        value = arithmetic.number(word) + arithmetic.number(probe["bias"])
        require(
            r["hidden"][j] == arithmetic.rounded(max(0, value)), "bias or activation"
        )


def greedy(menus):
    require(len(menus) == 2, "policy pair")
    for menu in menus:
        require(
            len(menu) == 13
            and all(
                type(a) is int and 0 <= a < min(5, 13 - i) for i, a in enumerate(menu)
            ),
            "greedy policy",
        )


def result(record, branch, name, widths):
    panel.fields(branch, "name built active loss changes greedy state")
    require(
        type(branch["built"]) is type(branch["active"]) is int
        and (branch["name"], branch["built"], branch["active"]) == (name, *widths),
        "table shape",
    )
    panel.sha(branch["state"])
    require(arithmetic.number(branch["loss"]) >= 0, "invalid loss")
    greedy(branch["greedy"])
    diff = branch["changes"]
    panel.fields(diff, " ".join(COUNTS))
    require(
        all(
            type(diff[k]) is int and 0 <= diff[k] <= limit
            for k, limit in COUNTS.items()
        ),
        "changed counts",
    )
    require(
        (branch["state"] != record["state"])
        == any(diff[k] for k in ("first", "second", "weights")),
        "state identity",
    )
    require(
        diff["weights"] or branch["greedy"] == record["greedy"],
        "action changed without weight change",
    )
    require(
        diff["targets"] or diff["predictions"] or branch["loss"] == record["loss"],
        "loss changed without input change",
    )
    return {
        "cases": 1,
        **{k: int(v > 0) for k, v in diff.items()},
        **{k: int(branch[k] != record[k]) for k in ("loss", "state", "greedy")},
    }


def validate(arch, seed, row, info, counts, updates):
    panel.fields(
        row,
        "seed completed replay input online target before state loss greedy branches",
    )
    checksum, x, m, n = info
    require(
        type(row["seed"]) is type(row["completed"]) is int
        and row["seed"] == seed
        and row["completed"] == 31
        and row["replay"] == checksum
        and panel.encoded(row["input"]) == panel.encoded(x),
        "fixed input",
    )
    panel.sha(row["before"])
    panel.sha(row["state"])
    require(arithmetic.number(row["loss"]) >= 0, "loss")
    greedy(row["greedy"])
    for network in ("online", "target"):
        projection(row, (arch, network), counts)
    dims = ((0, 0), (n, n), (n, 0 if n == 1 else n), (n, max(2, n)), (m, m))
    for arm, sizes, entry in zip(NAMES, dims, row["branches"], strict=True):
        changed = result(row, entry, arm, sizes)
        updates.setdefault((arch, n, arm), Counter()).update(changed)


def analysis():
    paths = ("source.sha256", "review.py", "arithmetic.py", "test_review.py")
    return "".join(
        f"{panel.digest(HERE / name)}  {(HERE / name).relative_to(build.prior.ROOT)}\n"
        for name in paths
    )


def run(folder, sources=False):
    require(
        analysis() == (HERE / "analysis.sha256").read_text(), "analysis source identity"
    )
    ids = build.registered(sources)
    paths = {
        folder / f"{a}.{ext}" for a in panel.ARCHES for ext in ("json", "jsonl.xz")
    }
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and set(folder.iterdir()) == paths
        and all(f.is_file() and not f.is_symlink() for f in paths),
        "incomplete or extra evidence",
    )
    expected, tally = screen.screen()
    require(
        (HERE / "seeds.txt").read_bytes() == expected.encode(), "different selection"
    )
    seeds = list(map(int, expected.splitlines()))
    info = {s: inputs(s) for s in seeds}
    counts, updates, records = {}, {}, {}
    versions = None
    for arch in panel.ARCHES:
        packed = lzma.decompress((folder / f"{arch}.jsonl.xz").read_bytes())
        meta = json.loads((folder / f"{arch}.json").read_bytes())
        observed = settings(arch, meta, packed, ids)
        require(versions is None or observed == versions, "toolchain mismatch")
        versions = observed
        rows = [json.loads(line) for line in packed.splitlines()]
        for seed, row in zip(seeds, rows, strict=True):
            validate(arch, seed, row, info[seed], counts, updates)
        records[arch] = rows
    cases = []
    example = None
    for seed, a, b in zip(seeds, *records.values(), strict=True):
        _, _, whole, suffix = info[seed]
        if suffix == 1 and example is None and a["online"]["witness"] is not None:
            example = {"seed": seed, "input": a["input"], **a["online"]["witness"]}
        note = {"seed": seed, "whole": whole, "suffix": suffix}
        for k in ("before", "state", "loss", "greedy"):
            note[k + "_equal"] = int(a[k] == b[k])
        for arch, r in zip(panel.ARCHES, (a, b), strict=True):
            note[arch + "_differing"] = ",".join(
                b["name"]
                for b in r["branches"]
                if any(b["changes"].values())
                or any(b[k] != r[k] for k in ("loss", "state", "greedy"))
            )
            candidate = r["branches"][1]
            probes = r["online"]["results"]
            expected_changes = 4 * difference(probes[0]["hidden"], probes[2]["hidden"])
            note[arch + "_projected"] = expected_changes if suffix == 1 else ""
            note.update({f"{arch}_{k}": candidate["changes"][k] for k in COUNTS})
            note.update(
                {
                    f"{arch}_{k}": int(candidate[k] != r[k])
                    for k in ("loss", "state", "greedy")
                }
            )
        cases.append(note)
    columns = [
        "cases",
        "raw",
        "hidden",
        "raw_coordinates",
        "hidden_coordinates",
        "fused",
        "split",
        "other",
        "missing",
    ]
    return {
        "records.sha256": "".join(
            f"{panel.digest(p)}  {p.name}\n" for p in sorted(paths)
        ),
        "selection.tsv": render(
            [{"suffix": k, "count": v} for k, v in sorted(tally.items())]
        ),
        "cases.tsv": render(cases),
        "checks.txt": status(cases),
        "updates.tsv": render(
            [
                {
                    "arch": a,
                    "suffix": n,
                    "method": k,
                    **{j: c[j] for j in ["cases", *COUNTS, "loss", "state", "greedy"]},
                }
                for (a, n, k), c in updates.items()
            ]
        ),
        "projection.tsv": render(
            [
                {"arch": a, "network": net, "rows": n, **{j: c[j] for j in columns}}
                for (a, net, n), c in counts.items()
            ]
        ),
        "example.json": json.dumps(example, sort_keys=True) + "\n",
    }


def status(cases):
    issues = []
    for r in cases:
        label = f"seed {r['seed']}"
        if not r["before_equal"]:
            issues.append(f"{label} has different initial states across processors")
        for arch in panel.ARCHES:
            methods = set(r[arch + "_differing"].split(","))
            if "restart" in methods or (r["suffix"] == 1 and "guard" in methods):
                issues.append(
                    f"{label} has different restored cursor results on {arch}"
                )
    if issues:
        return "\n".join(issues) + "\n"
    return "Matched initial states and restored cursor results in all selected cases.\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--sources", action="store_true")
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    tables = run(args.records, args.sources)
    if args.export:
        args.export.mkdir()
    for name, text in tables.items():
        path = (args.export or HERE) / name
        if args.export:
            path.write_bytes(text.encode())
        require(path.read_bytes() == text.encode(), f"changed {name}")
    print(tables["checks.txt"], end="")
    print(tables["updates.tsv"], end="")
    require(
        tables["checks.txt"].startswith("Matched"),
        "different initial or restored cursor state",
    )


if __name__ == "__main__":
    main()
