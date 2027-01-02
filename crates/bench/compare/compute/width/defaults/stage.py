"""Select the game controls and bind the transfer and extension before testing."""

import argparse
from pathlib import Path

from records import (
    CELLS,
    GRID,
    HERE,
    ROOT,
    TEST,
    TRAIN,
    digest,
    effective,
    jobs,
    panel,
    require,
    salts,
    table,
)

SCOPES = {**{f"{p}.{b}": ((p, b),) for p, b in CELLS}, "Global": CELLS}


def source():
    ref = HERE / "source.sha256"
    paths = [s.split("  ", 1)[1] for s in ref.read_text().splitlines()]
    required = {
        "Cargo.toml",
        "Cargo.lock",
        "src/lib.rs",
        "crates/bench/Cargo.toml",
        "crates/envs/Cargo.toml",
        "crates/validation/Cargo.toml",
    }
    required.update(
        str(p.relative_to(ROOT))
        for p in [
            *(
                HERE / x
                for x in (
                    "method.rs",
                    "main.rs",
                    "build.py",
                    "protocol.md",
                    "commitments.json",
                    "stage.py",
                    "records.py",
                    "tools.tsv",
                )
            ),
            *(
                HERE.parent / x
                for x in (
                    "endgame/endgame.rs",
                    "endgame/oracle.rs",
                    "oracle.py",
                    "plan.py",
                )
            ),
            ROOT / "crates/bench/compare/src/othello.rs",
        ]
    )
    require(required.issubset(paths) and sorted(set(paths)) == paths, "missing source")
    require(
        all(not Path(p).is_absolute() and ".." not in Path(p).parts for p in paths),
        "source path",
    )
    require(
        digest("".join(n + "\n" for n in paths if n.startswith("src/")).encode())
        == "80165cd1315656b664e3f6fd8a1d4774442fd2a268508daeddb2ba9fd6c08e11",
        "compiled library files",
    )
    text = "".join(f"{digest((ROOT / n).read_bytes())}  {n}\n" for n in paths)
    require(text == ref.read_text(), "source digest")


def aliases(cells):
    seen = set()
    for name in GRID:
        identity = tuple(effective(name, 11, b) for _, b in cells)
        if identity not in seen:
            seen.add(identity)
            yield name


def ranking(data, cells, names):
    scores = []
    for m in names:
        regret = rows = 0
        for cell in cells:
            for board in data:
                x = board.play(cell, m)
                regret += max(board.labels.values()) - x.value
                rows += x.rows
        scores.append((regret, int(m != "T16"), rows, m))
    return sorted(scores)


def select(groups):
    picks = {}
    scores = []
    for label, cells in SCOPES.items():
        options = list(aliases(cells))
        for p in TRAIN:
            values = ranking(groups[p], cells, options)
            diff = sum(
                max(x.labels.values()) - min(x.labels.values()) for x in groups[p]
            ) * len(cells)
            for r, (loss, _, rows, name) in enumerate(values, 1):
                scores.append(
                    (p, label, name, r, loss, diff, loss / max(diff, 1), rows)
                )
            if p == "dev":
                options = [x[-1] for x in values[:4]]
                if "T16" not in options:
                    options.append("T16")
            else:
                picks[label] = values[0][-1]
    return picks, table("panel target name rank regret opportunity ratio rows", scores)


def mapping(picks, transfer=None):
    plans = {
        "Local": {(p, b): picks[f"{p}.{b}"] for p, b in CELLS},
        "Global": dict.fromkeys(CELLS, picks["Global"]),
    }
    if transfer is not None:
        plans["Transfer"] = dict.fromkeys(CELLS, transfer)
    return plans


def charge(data, cells, choice):
    delta = count = visits = rows = ns = old_v = old_r = old_t = 0
    for board in data:
        for cell in cells:
            x, y = board.play(cell, choice[cell]), board.play(cell, "T16")
            count += 1
            delta += x.value - y.value
            visits += x.visits
            old_v += y.visits
            rows += x.rows
            old_r += y.rows
            ns += x.ns
            old_t += y.ns
    return delta / count, visits / old_v, rows / old_r, ns / old_t


def passes(d, v):
    costs = max(*d[1:3], *v[1:3]) <= 1.02
    gain = d[0] > 0 and v[0] >= 0.01
    saving = min(d[0], v[0]) >= -0.01 and v[3] <= 0.95
    return costs and (gain or saving)


def screen(groups, picks):
    output = []
    for name, choice in mapping(picks).items():
        for label, cells in SCOPES.items():
            a, b = [charge(groups[p], cells, choice) for p in TRAIN]
            output.append((name, label, *a, *b, passes(a, b)))
    return table(
        "policy scope d_gain d_visits d_rows d_time v_gain v_visits v_rows v_time extend",
        output,
    )


def locked(tables, signatures, names):
    parts = [(f"{p}.decisions", signatures[p]) for p in TRAIN]
    parts.append(("source.sha256", digest((HERE / "source.sha256").read_bytes())))
    parts.extend((name, digest(tables[name].encode())) for name in names)
    return "".join(f"{sig}  {name}\n" for name, sig in parts)


def training(groups, signatures):
    picks, ranks = select(groups)
    tables = {
        "selection.tsv": table("scope code", picks.items()),
        "ranking.tsv": ranks,
        "screen.tsv": screen(groups, picks),
    }
    tables["selection.sha256"] = locked(tables, signatures, tables)
    return picks, tables


def extension(picks, summary):
    x = summary["transfer.tsv"].strip().split()
    require(
        len(x) == 3
        and x[0] == "Global"
        and x[1] in GRID
        and len(x[2]) == 64
        and bytes.fromhex(x[2]).hex() == x[2],
        "transfer",
    )
    active = {
        line.split()[0]
        for line in summary["screen.tsv"].splitlines()[1:]
        if line.split()[-1] == "1"
    }
    plans = mapping(picks, x[1])
    tail = None
    if active:
        active.add("Transfer")
        tail = {c: sorted({"T16", *(plans[k][c] for k in active)}) for c in CELLS}
    return plans, active, tail


def write(target, tables):
    target.mkdir(parents=True, exist_ok=True)
    for name, text in tables.items():
        with (target / name).open("x") as out:
            out.write(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.json")
    parser.add_argument("--source", action="store_true", required=True)
    parser.add_argument("--oracle", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--jobs", choices=TRAIN + TEST)
    modes.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    source()
    names = (
        () if args.jobs == "dev" else TRAIN[:1] if args.jobs == "validation" else TRAIN
    )
    keys = salts(args.seeds, names)
    groups = {}
    signatures = {}
    tail = None
    for p in names:
        data, _, signatures[p], _ = panel(args.records, p, keys[p], oracle=args.oracle)
        groups[p] = data
    if names == TRAIN:
        picks, tables = training(groups, signatures)
        if args.freeze:
            write(args.freeze, tables)
            return
        # The original host's time ratios set the extension even for a fresh replay.
        tables["screen.tsv"] = (HERE / "screen.tsv").read_text()
        for n in ("ranking.tsv", "selection.tsv"):
            require(tables[n] == (HERE / n).read_text(), "training result")
        names = ("selection.tsv", "ranking.tsv", "screen.tsv")
        require(
            locked(tables, signatures, names)
            == (HERE / "selection.sha256").read_text(),
            "selection lock",
        )
        tables["transfer.tsv"] = (HERE / "transfer.tsv").read_text()
        require(
            locked(tables, signatures, (*names, "transfer.tsv"))
            == (HERE / "blind.sha256").read_text(),
            "blind lock",
        )
        _, _, tail = extension(picks, tables)
    active = TRAIN + TEST
    keys = salts(args.seeds, active[: active.index(args.jobs) + 1])
    for line in jobs(args.jobs, keys[args.jobs], tail):
        print(line)


if __name__ == "__main__":
    main()
