"""Check Rust certificates against rational bounds and direct decimal cross-entropy gains."""

import subprocess
import tempfile
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as F
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP = 2**64 - 1
DRIVER = """
mod certify;
fn main() {
    for line in std::io::stdin().lines() {
        let row: Vec<u64> = line.unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect();
        let (paid, values) = row[3..].split_at((row.len() - 3) / 2);
        match certify::proposal(row[0], paid, values, row[1], row[2]) {
            Some((k, bound)) => println!("{k} {bound:e}"),
            None => println!("-"),
        }
    }
}
"""


def run(menus):
    records = []
    for prior, known, low, high in menus:
        fields = (sum(prior), low, high, *prior[: len(known)], *known)
        records.append(" ".join(map(str, fields)))
    with tempfile.TemporaryDirectory() as temp:
        worker = Path(temp) / "check"
        subprocess.run(
            ["rustc", "--edition=2024", "-O", "-Dwarnings", "-", "-o", worker],
            cwd=HERE,
            input=DRIVER,
            text=True,
            check=True,
        )
        return subprocess.check_output(
            [worker], input="\n".join(records) + "\n", text=True
        ).splitlines()


def verify(menu, answer):
    prior, known, low, high = menu
    k, score = answer.split()
    k, score = int(k), F.from_float(float(score))
    assert min(known) <= k <= max(known) and score > 0
    count = len(known)
    proposed = known + (k,) * (len(prior) - count)
    weights = [p * t for p, t in zip(prior, proposed, strict=True)]
    x = sum(prior) * k
    d = x - sum(weights)
    remainder = sum(
        F(3 * p * (t - k) ** 2, 2 * (2 * k + t))
        for p, t in zip(prior[:count], known, strict=True)
    )
    changes = [
        (D(a * sum(prior)) / (p * sum(weights))).ln()
        for a, p in zip(weights, prior, strict=True)
    ]
    choices = range(low, high + 1) if high <= 8 else (low, high)
    checked = 0
    for rest in product(choices, repeat=len(prior) - count):
        true = [p * t for p, t in zip(prior, known + rest, strict=True)]
        z = sum(true)
        rational = F(d, x) + (remainder - d) / z
        gain = sum(t * a for t, a in zip(true, changes, strict=True)) / z
        assert score <= rational and D(score.numerator) / score.denominator <= gain
        checked += 1
    return checked


def main():
    menus = [((2, 3, 5, 7), known, 1, 8) for known in product(range(1, 9), repeat=2)]
    menus += [
        ((1, 1, 1), (1, TOP), 1, TOP),
        ((1, 1, 1), (TOP - 2, TOP), 1, TOP),
        ((TOP - 2, 1, 1), (TOP - 2, TOP), 1, TOP),
        ((1, 2, 1), (2**63, 2**63 + 1024), 1, TOP),
        ((1, 1, 1, 1), (1, 2), 1, 2),
    ]
    results = run(menus)
    assert results[-1] == "-"
    passed = worlds = 0
    for menu, answer in zip(menus, results, strict=True):
        if answer != "-":
            worlds += verify(menu, answer)
            passed += 1
    assert passed and all(answer != "-" for answer in results[-5:-2])
    print(f"{passed} certified menus out of {len(menus)}, {worlds} completions checked")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    with localcontext() as ctx:
        ctx.prec = 128
        main()
