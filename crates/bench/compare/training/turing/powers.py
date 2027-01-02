"""Measure rounding error in the coefficients actually produced by the two Rust functions."""

import argparse
import hashlib
import struct
import subprocess
from decimal import Decimal, localcontext
from pathlib import Path

from accuracy import require

ORIGINAL = "9fd2f60752bf3f1d93a5b80e4d8a3bc16e4347fd20d41ff065c7b5b0ad1d9cc0"
WIDER = "d8b207f633b96c787d62593abf5405ea255a2238b417f32447c37e62845352ce"


def rust_function(path, digest, name):
    source = path.read_bytes()
    require(hashlib.sha256(source).hexdigest() == digest, "changed Adam source")
    text = source.decode()
    start = text.index("pub(crate) fn correction(")
    function = text[start : text.index("\n}", start) + 2]
    betas = text[
        text.index("const BETA1") : text.index("\n", text.index("const EPSILON"))
    ]
    return "mod " + name + " {\nuse super::Error;\n" + betas + "\n" + function + "\n}\n"


def build(directory, original, wider):
    directory.mkdir()
    path = directory / "compare.rs"
    program = directory / "compare"
    path.write_text(
        "#[derive(Debug)]\nenum Error { Dimensions }\n"
        + rust_function(original, ORIGINAL, "old")
        + rust_function(wider, WIDER, "new")
        + """
fn main() {
    for line in std::io::stdin().lines() {
        let n: usize = line.unwrap().parse().unwrap();
        let (a, b) = old::correction(n).unwrap();
        let (c, d) = new::correction(n).unwrap();
        println!("{} {} {} {} {}", n, a.to_bits(), b.to_bits(), c.to_bits(), d.to_bits());
    }
}
"""
    )
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", path, "-o", program],
        check=True,
    )
    return program.resolve()


def bits(number):
    return struct.unpack("<I", struct.pack("<f", float(number)))[0]


def value(word):
    return Decimal.from_float(struct.unpack("<f", struct.pack("<I", word))[0])


def nearest(number):
    near = bits(number)
    return min(
        range(near - 1, near + 2),
        key=lambda x: (abs(value(x) - number), x % 2),
    )


def exact(steps, precision):
    # The optimizer rounds these constants before computing f32 moments.
    with localcontext() as ctx:
        ctx.prec = precision
        b1, b2, eps = (value(bits(x)) for x in (0.9, 0.999, 1e-5))
        for n in steps:
            root = (1 - b2**n).sqrt()
            yield nearest(root / (1 - b1**n)), nearest(eps * root)


def audit(program, out):
    steps = sorted(
        set(range(1, 16385)).union(
            range(16384, 100001, 61),
            {2**31 - 1},
            (2**j + delta for j in range(16, 31) for delta in (-1, 0, 1)),
        )
    )
    result = subprocess.run(
        [program],
        input="".join(f"{n}\n" for n in steps),
        capture_output=True,
        text=True,
        check=True,
    )
    out.write_text(result.stdout)
    errors = [[], [], [], []]
    for n, row, a, b in zip(
        steps,
        result.stdout.splitlines(),
        exact(steps, 70),
        exact(steps, 110),
        strict=True,
    ):
        require(a == b, "insufficient precision")
        t, *records = map(int, row.split())
        require(n == t, "wrong step")
        for word, rounded, column in zip(records, a + a, errors, strict=True):
            column.append((abs(word - rounded), n))
    for name, column in zip(
        ("scale", "eps", "wide-scale", "wide-eps"), errors, strict=True
    ):
        print(
            name,
            "steps",
            len(column),
            "rounded",
            sum(e == 0 for e, _ in column),
            "max ULP at",
            max(column),
        )
    require(all(max(x)[0] <= 1 for x in errors[-2:]), "wider error over one ULP")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("original", type=Path)
    cli.add_argument("wider", type=Path)
    args = cli.parse_args()
    worker = build(args.destination, args.original, args.wider)
    audit(worker, args.destination / "words.txt")
