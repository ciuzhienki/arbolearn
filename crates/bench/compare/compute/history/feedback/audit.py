"""Post-screen check using second differences and a separate scalar covariance."""

from math import erf, isclose, sqrt

from feedback import COUPLED, EARLY, LATE, NOISE, RATES, SWITCH, evaluate, select


def inertia(name, d, rho, eta):
    if name == "Z":
        return 1 - eta * (1 - d * rho)
    if name == "D":
        return 1 - eta * (1 - d)
    # Use the separately simplified expressions for each rule and these discounts.
    slope = {
        "X": 0.1,
        "Y": 0.1 * (1 - rho * d),
        "Half": 0.1 * (1 - rho * d / 2),
        "C": 0.1 - rho * (d - 0.9),
    }
    return 1 - eta * slope[name]


def check(name, eta, rho, flip, reset, deployments):
    d = 0.99
    momentum = inertia(name, d, rho, eta)
    x = dx = vx = vd = cov = 0
    count = 0
    n = 0
    rows = 0
    totals = [[0.0] * 5 for _ in deployments]
    for t in range(1, 672):
        if reset and t == SWITCH + 1:
            x += (n - 1) * dx
            vx += 2 * (n - 1) * cov + (n - 1) ** 2 * vd
            n = dx = vd = cov = 0
        n += 1
        level = -1 if flip and t > SWITCH else 1
        a = eta * (1 - d * rho) / n
        b = momentum * (n - 2) / n
        dx = a * (level - x) + b * dx
        x += dx
        cross = b * cov - a * vx
        vd = b * b * vd + a * a * vx - 2 * a * b * cov + (eta * NOISE / n) ** 2
        vx += vd + 2 * cross
        cov = vd + cross
        for i, (stops, threshold, _) in enumerate(deployments):
            if t in stops:
                right = erf((x - threshold / d) / sqrt(2 * vx))
                wrong = (1 - level * right) / 2
                bias2 = (x - level) ** 2
                values = (
                    bias2 + vx,
                    bias2,
                    vx,
                    wrong,
                    wrong * abs(d * level - threshold),
                )
                for j, v in enumerate(values):
                    totals[i][j] += v
                rows += 1

    for (window, _, want), got in zip(deployments, totals, strict=True):
        count += len(got)
        for i, target in enumerate(want):
            value = got[i] / len(window)
            if not isclose(value, target, rel_tol=1e-9, abs_tol=1e-11):
                raise ArithmeticError(name, eta, rho, value, target)
    return count, rows


def main():
    choices, _ = select()
    fields, stops = 0, 0
    for name in COUPLED + ("Z",):
        eta = choices[name, "x"][1]
        for rho in (1, 0.95, -1):
            early, late, flip, _, reset = evaluate(name, eta, 0.99, rho, True)["x"]
            for change, restart, requests in (
                (False, False, [(EARLY, 0.58, early), (LATE, 0.58, late)]),
                (True, False, [(LATE, 0, flip)]),
                (True, True, [(LATE, 0, reset)]),
            ):
                n, k = check(name, eta, rho, change, restart, requests)
                fields += n
                stops += k
    # Identical rates isolate the persistent component from development choices.
    for rate in RATES:
        reference = evaluate("Z", rate, 0.99, 1, True)["x"]
        for name in ("C", "D"):
            got = evaluate(name, rate, 0.99, 1, True)["x"]
            for one, two in zip(reference, got, strict=True):
                for x, y in zip(one, two, strict=True):
                    if not isclose(x, y, rel_tol=1e-9, abs_tol=1e-11):
                        raise ArithmeticError(rate, name, x, y)
    print(
        fields, "fields over", stops, "requested times and", len(RATES), "matched rates"
    )


if __name__ == "__main__":
    main()
