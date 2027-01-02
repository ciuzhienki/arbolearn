# usage: python3 -BS failure.py --records DIR [--sources] [--export NEW_DIR]
"""Verify the observed numerical failure, keeping the complete timing review strict."""

import argparse
import json
import struct
import tarfile
from fractions import Fraction
from pathlib import Path

import build
import model
import panel
from model import require
from review import render

HERE = Path(__file__).resolve().parent
USAGE = "python3 -BS failure.py --records DIR [--sources] [--export NEW_DIR]"
ARM = ("develop", "validation")
PARTIAL = "aarch64-a.partial.tar.xz"
TRIAL = 3
SEED = 126228760


def files(folder):
    names = panel.names("x86_64", panel.PANELS) | panel.names("aarch64", ARM)
    names.update(
        ("aarch64-a.attempt.json", PARTIAL, "row-aarch64.txt", "row-x86_64.txt")
    )
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and {p.name for p in folder.iterdir()} == names
        and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "incomplete or extra failure evidence",
    )
    return "".join(f"{panel.digest(folder / n)}  {n}\n" for n in sorted(names))


def archive(path):
    names = {"started.json", "before.json", "3/mismatch.json"}
    for i in range(4):
        names.update(
            f"{i}/{n}"
            for n in ("before.json", "after.json", "panel.json", "rows.jsonl")
        )
    data = {}
    with tarfile.open(path, "r:xz") as src:
        for member in src:
            n = member.name
            require(
                member.isfile()
                and n in names
                and n not in data
                and 0 < member.size < 1_000_000,
                "unexpected partial file",
            )
            data[n] = src.extractfile(member).read()
    require(set(data) == names, "incomplete partial evidence")
    return data


def cuts():
    digest, rows = model.replay(SEED, "mix")
    out = []
    for completed in model.CUTS:
        block = completed // model.BLOCK * model.BLOCK
        span, _ = model.choose(rows, block, "resume", ())
        require(span == 32, "changed span")
        start = completed // span * span
        end = start + span
        before = set.union(*(item[1] for item in rows[start:end]))
        after = set.union(*(item[1] for item in rows[completed:end]))
        out.append(
            {
                "seed": SEED,
                "completed": completed,
                "batch": rows[completed][0],
                "span": span,
                "remaining": end - completed,
                "full_rows": len(before),
                "restored_rows": len(after),
                "restored_stock": ",".join(map(str, sorted(after))),
            }
        )
    return digest, out


def arithmetic():
    """Reconstruct the exact product and the two binary32 rounding paths."""
    eps = Fraction(1, 2**23)
    c = Fraction(1, 16)
    product = (1 + eps) * c * (eps - 1)
    rounded = struct.unpack("<f", struct.pack("<f", product))[0]
    require(product + c == Fraction(1, 2**50) and rounded == -c, "rounding example")
    return tuple(struct.pack(">f", n).hex() for n in (product + c, rounded + c))


def projections(folder):
    fused, split = arithmetic()
    out = []
    for arch in panel.ARCHES:
        expected = [f"fused={fused} split={split}"]
        single = split if arch == "aarch64" else fused
        for shape in ("3x2", "13x127", "13x128"):
            bits = [single, fused, fused, fused]
            expected.append(f"shape={shape} rows=1,2,4,10 bits=[{', '.join(bits)}]")
            out.append(
                {"arch": arch, "shape": shape, "rows_1": single, "rows_2_4_10": fused}
            )
        require(
            (folder / f"row-{arch}.txt").read_bytes()
            == ("\n".join(expected) + "\n").encode(),
            "row arithmetic differs",
        )
    return out


def first_row(rows, selected):
    """The fourth child wrote Eight before failing on Mix. There is no trial footer."""
    tasks = panel.order(model.CASES, TRIAL)
    require(len(rows) == 1 and tasks[:2] == ["eight", "mix"], "failure location")
    row = rows[0]
    panel.fields(
        row,
        "process seed trial workload common replay check timings state losses greedy greedy_target",
    )
    stamp = row["process"]
    panel.fields(stamp, "pid warmup generation tick_ns median_tick_ns")
    require(
        all(panel.positive(x) for x in stamp.values())
        and stamp["warmup"] == panel.WARMUP
        and stamp["tick_ns"] <= stamp["median_tick_ns"]
        and panel.positive(row["common"])
        and panel.positive(row["check"])
        and panel.encoded([row["seed"], row["trial"], row["workload"]])
        == panel.encoded([SEED, TRIAL, "eight"]),
        "partial row identity",
    )
    checksum, ledger = model.sample(SEED, "eight", tuple(selected))
    arms = panel.order(model.ARMS, model.CASES.index("eight") + TRIAL) + ["resume"]
    require(
        [t["arm"] for t in row["timings"]] == arms and row["replay"] == checksum,
        "partial replay or arm order",
    )
    for t in row["timings"]:
        panel.check_fit(t, ledger[t["arm"]])


def interrupted(folder, host, cfg, values, previous, selected):
    data = archive(folder / PARTIAL)
    require(
        data["started.json"] == (folder / "aarch64-develop.attempt.json").read_bytes()
        and (folder / "aarch64-a.attempt.json").read_bytes()
        == panel.encoded(panel.attempt("a", host, cfg, previous, selected)),
        "missing start or broken attempt chain",
    )
    panel.check_load(json.loads(data["before.json"]), host)
    completed = []
    for i in range(TRIAL + 1):
        seed = values[panel.PANELS["a"][0] + i]
        request = {
            "seed": seed,
            "selected": selected,
            "trial": i,
            "warmup": panel.WARMUP,
        }
        require(
            data[f"{i}/panel.json"] == panel.encoded(request),
            "partial seed or selection",
        )
        for stage in ("before", "after"):
            sample = json.loads(data[f"{i}/{stage}.json"])
            if stage == "after":
                status = sample.pop("status")
                require(
                    type(status) is int and status == (101 if i == TRIAL else 0),
                    "child exit",
                )
            panel.fields(sample, "cpu governor")
            panel.check_load(sample["cpu"], host, [sample["governor"]])
        rows = [json.loads(line) for line in data[f"{i}/rows.jsonl"].splitlines()]
        if i == TRIAL:
            require(seed == SEED, "failed seed")
            first_row(rows, selected)
        else:
            panel.check_rows(rows, seed, i, selected)
        completed.extend(rows)
    return completed, json.loads(data["3/mismatch.json"])


def mismatch(record, reference):
    panel.fields(record, "seed workload arm losses state greedy")
    require(
        (record["seed"], record["workload"], record["arm"]) == (SEED, "mix", "resume"),
        "different numerical failure",
    )
    for field in ("losses", "state"):
        first, resumed = record[field]
        panel.sha(first)
        panel.sha(resumed)
        require(
            first == reference[field] and first != resumed, "expected digest mismatch"
        )
    greedy = [reference["greedy"], reference["greedy_target"]]
    require(
        panel.encoded(record["greedy"]) == panel.encoded([greedy, greedy]),
        "changed greedy policy",
    )


def run(folder, sources=False):
    checksums = files(folder)
    ids = build.registered() if sources else build.inventory()
    require(ids == (HERE / "source.sha256").read_bytes(), "study source identity")
    commitment = (HERE / "seeds.sha256").read_text().split()[0]
    values = panel.seeds(HERE / "seeds.txt", commitment)
    identities = {
        "study": build.sha(ids),
        "source": (HERE / "base.sha256").read_text().split()[0],
        "seeds": commitment,
        **{k: panel.digest(p) for k, p in build.PROGRAMS.items()},
    }
    costs = []
    groups = {}
    for arch, phases in (("x86_64", panel.PANELS), ("aarch64", ARM)):
        first = json.loads((folder / f"{arch}-develop.attempt.json").read_bytes())
        host, cfg = first["host"], first["build"]
        require(
            host["arch"] == arch and all(cfg[k] == v for k, v in identities.items()),
            "build identity",
        )
        identities.update({k: cfg[k] for k in ("rustc", "cargo", "cross", "zig")})
        headers, panels, _, previous, selected, _ = panel.read(
            folder, phases, host, cfg, values
        )
        rows = [r for p in phases for r in panels[p]]
        if arch == "aarch64":
            partial, failure = interrupted(
                folder, host, cfg, values, previous, selected
            )
            rows.extend(partial)
            panels["a"] = partial
        for key, part in panels.items():
            fits = [t for r in part for t in r["timings"]]
            costs.append(
                {
                    "arch": arch,
                    "panel": key,
                    "complete": int(key in headers),
                    "agreed_rows": len(part),
                    "agreed_fits": len(fits),
                    "agreed_fit_ns": sum(t["elapsed"] for t in fits),
                    "panel_ns": headers.get(key, {}).get("elapsed_ns", "unknown"),
                }
            )
        groups[arch] = {(r["seed"], r["workload"]): r for r in rows}
    arm, full = groups["aarch64"], groups["x86_64"]
    require(len(arm) == 29 and len(full) == 336, "observation count")
    for key, r in arm.items():
        require(
            all(
                panel.encoded(r[k]) == panel.encoded(full[key][k])
                for k in panel.RESULTS
            ),
            "different completed results",
        )
    reference = full[SEED, "mix"]
    mismatch(failure, reference)
    checksum, spans = cuts()
    require(checksum == reference["replay"], "failure input")
    comparisons = [
        {
            "seed": SEED,
            "workload": "mix",
            "trial": TRIAL,
            "field": k,
            "cursor": failure[k][0],
            "resume": failure[k][1],
        }
        for k in ("losses", "state")
    ]
    return {
        "records.sha256": checksums,
        "mismatch.tsv": render(comparisons),
        "cuts.tsv": render(spans),
        "stopped.tsv": render(costs),
        "arithmetic.tsv": render(projections(folder)),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--sources", action="store_true")
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    tables = run(args.records, args.sources)
    if args.export:
        args.export.mkdir()
    for name, data in tables.items():
        path = (args.export or HERE) / name
        if args.export:
            path.write_bytes(data.encode())
        require(path.read_bytes() == data.encode(), f"changed {name}")
    print("NUMERICAL FAILURE CONFIRMED. Arm stopped during Mix in blind A, trial 3.")
    print("The timing study is incomplete. No timing result qualifies.")


if __name__ == "__main__":
    main()
