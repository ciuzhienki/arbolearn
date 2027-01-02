"""Reproduce the Arm screens from a registered direct reader and the final correction."""

import argparse
from pathlib import Path

import plain
from stage import DEVICE, LEAN, apply, replace, require, signature

INVENTORIES = {
    "lean": LEAN,
    "raw": "31dfd87df500d69dc12cb4e9c613cc460a3ec173c9f7eac76160eed0a47c0ea1",
    "scan": "6139b16014e5813c8719a54dbf04ed743ff5cddfef7b93c21f4eab76643ef474",
    "single": "3963e7f1d7c2c05be63b2918aafa36e35a468f78d2ff873f1ff04a651b5b887a",
}


def stage(out, name):
    files = plain.prepare(out, True)
    kernel = out / DEVICE / "kernel"
    e = kernel / "expectation.rs"
    r = kernel / "revalue.rs"
    backup = kernel / "revalue/prior.rs"
    original = e.read_text()
    weights = r.read_text()
    direct = backup.read_text()
    apply(out, False, visits=True)
    if name != "lean":
        # Reconstruct versions before the layout specialization.
        code = e.read_text()
        start = code.index("// Interior visit weights")
        end = code.index("// A decision report includes")
        anchor = original.index("// A decision report includes")
        text = original[:anchor] + code[start:end] + original[anchor:]
        e.write_text(
            text.replace(
                "weight(d, data, node, a)",
                "supported(d, tree, data, node, a, child, counted)",
            ).replace(
                "        supported(d, tree, data, node, a, child, counted)\n",
                "        weight(d, data, node, a)\n",
            )
        )
        backup.write_text(direct)
    if name == "scan":
        r.write_text(weights)
        replace(
            r,
            "                data[start + a * d.stride] = count;",
            """                if publish || d.columns {
                    data[start + a * d.stride] = count;
                }""",
        )
    if name == "single":
        replace(
            r,
            "    let start = weights_start(d, node);\n    for a in 0..d.a {",
            """    let start = weights_start(d, node);
    let single = !publish && !chance && tree[node + 4 * d.n] == 2;
    for a in 0..d.a {""",
        )
        replace(
            r,
            "                let x = data[payoff(d, child, actor)];\n                if x >= best {",
            """                if single {
                    winner = child;
                    break;
                }
                let x = data[payoff(d, child, actor)];
                if x >= best {""",
        )
    require(signature(out, files) == INVENTORIES[name], f"unexpected {name} reader")
    return signature(out, [p.relative_to(out) for p in out.rglob("*") if p.is_file()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--arms", nargs="+", choices=INVENTORIES, default=["lean"])
    args = cli.parse_args()
    for arm in args.arms:
        print(stage(args.directory.resolve() / arm, arm), arm)
