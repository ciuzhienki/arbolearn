"""Regenerate all analytic checks. No external inputs or sampled trials."""

import argparse
import hashlib
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path

from chance import (
    BANK,
    BUDGETS,
    HALF,
    RATES,
    SIZES,
    adapter,
    deploy,
    forecast,
    inspect,
    score,
    signal_table,
    witness,
)

HERE = Path(__file__).resolve().parent


def require(ok):
    if not ok:
        raise ArithmeticError("unexpected value, decision, or cost")


def risks():
    yield [
        "g",
        "p",
        "n",
        "method",
        "public_mass",
        "go",
        "reward",
        "regret",
        "loss",
        "wrong",
        "bias",
        "mse",
        "predictions",
        "terminal_credits",
        "terminal_calls",
        "draws",
        "table_reads",
        "lotteries",
    ]
    for g in (F(1, 16), F(1, 128)):
        for p in (F(0), g / 2, g, 2 * g):
            for n in BUDGETS:
                for name, mass in (
                    ("Cache", None),
                    ("Redraw", None),
                    ("Covered", p),
                    ("Complete", p),
                    ("Stale", g / 2),
                    ("Pair", None),
                ):
                    if name == "Pair" and p not in (0, 2 * g):
                        continue
                    plan = adapter(
                        name, g, n, forecast(g, mass) if mass is not None else None
                    )
                    result = score(plan, g, p)
                    go, reward, regret, loss, wrong, bias, mse = result
                    require(regret == max(0, g - p) - reward and loss == p * go)
                    require(1 <= plan.values <= n and 0 <= wrong <= 1)
                    if name in ("Cache", "Redraw"):
                        require(bias == 0 and mse == p * (1 - p) / plan.draws)
                    if name == "Covered":
                        require(bias == p * (1 - p) ** n - (1 - p) * p**n)
                    if name == "Complete":
                        require(mse == bias == wrong == 0)
                    if name == "Cache":
                        require(go == 1 - p)
                    if name == "Pair":
                        require(wrong == witness(g, n)[0])
                    yield (
                        g,
                        p,
                        n,
                        name,
                        mass,
                        *result,
                        1,
                        2 * n,
                        1 + plan.values,
                        plan.draws,
                        plan.reads,
                        plan.lottery,
                    )


def bounds():
    yield ["g", "draws", "clean", "error", "regret", "go_clean"]
    for g in (F(1, 16), F(1, 128)):
        for n in (1, *BUDGETS):
            error, go = witness(g, n)
            clean = (1 - 2 * g) ** n
            require(error == go * clean == 1 - go)
            yield g, n, clean, error, g * error, go


def signals():
    yield [
        "actual",
        "public",
        "n",
        "rule",
        "public_pairs",
        "groups",
        "predictions",
        "terminal_calls",
        "terminal_credits",
        "model_reads",
        "estimate",
        "inspect",
        "reward",
        "regret",
        "miss",
        "deployment_steps",
    ]
    for actual, public in [*((r, r) for r in RATES), (HALF, F(7, 8))]:
        model = signal_table(public)
        for n in (0, *SIZES):
            for private in (False, True):
                plan = inspect(model, n, private)
                outcome = deploy(plan.enter, actual)
                if plan.enter is None:
                    require(
                        n == 8
                        and public < 1
                        and plan.predictions == plan.terminals == 0
                    )
                else:
                    require(plan.predictions + plan.credits == (2 * n + 1 if n else 0))
                    require(plan.terminals == 1 + 2 * len(model))
                    require(not n or plan.credits >= plan.terminals)
                    require(outcome[0] <= max(BANK, actual))
                    if not n:
                        require(plan.value == (1 if private else public))
                rule = "Private" if private else "Legal"
                yield (
                    actual,
                    public,
                    n,
                    rule,
                    len(model),
                    *plan[:4],
                    1,
                    plan.value,
                    plan.enter,
                    *outcome,
                )


def display(v):
    if v is None:
        return "NA"
    if isinstance(v, (str, int)):
        return str(v)
    if isinstance(v, F):
        with localcontext(prec=12):
            return str(Decimal(v.numerator) / v.denominator)
    return f"{v:.12g}"


def run(folder=None):
    names = ("protocol.md", "chance.py", "review.py", "test_chance.py")
    body = "".join(
        f"{hashlib.sha256((HERE / file).read_bytes()).hexdigest()}  {file}\n"
        for file in names
    )
    if (HERE / "inputs.sha256").read_text() != body:
        raise ValueError("changed source inventory")
    if folder is not None:
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            raise ValueError("need an empty export folder")
    for fn in (risks, bounds, signals):
        name = fn.__name__ + ".tsv"
        body = "".join("\t".join(map(display, row)) + "\n" for row in fn()).encode()
        if folder is None:
            if (HERE / name).read_bytes() != body:
                raise ValueError(f"mismatch: {name}")
        else:
            (folder / name).write_bytes(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    run(parser.parse_args().export)
    print("Recomputed all chance, information, and lower bound checks.")
