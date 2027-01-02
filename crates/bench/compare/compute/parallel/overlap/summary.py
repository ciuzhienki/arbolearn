"""Equal-weight descriptive margins, costs, slices, and center sensitivity."""

from fractions import Fraction as F

from blocks import lower, upper
from catalog import NAMES
from geometry import COSTS, DEN, SETTINGS, TICKS, center_reference, sqrt_up, truth


def keys(row, c, t):
    b, l, g = row.scene
    s, p, e = row.variant
    margin = abs(t.margin(c))
    return (
        "all",
        f"direction={b}",
        f"tilt={l}",
        f"gate={int(g)}",
        f"shock={s}",
        f"p={p}",
        f"twice_error={e}",
        f"nonzero_error={int(e != 0)}",
        f"cost_eighths={c}",
        f"cost={c}/8,gate={int(g)},shock={s}",
        f"near={int(margin * 1024 <= DEN)}",
        f"border={int(abs(margin - DEN // 8) * 1024 <= DEN)}",
    )


def slices(blocks):
    n = len(blocks.block)
    groups = {}
    counts = {}
    for row in blocks.rows:
        t = truth(*row.scene)
        sigma, p, e = row.variant
        for c, masks in zip(COSTS, row.bits, strict=True):
            g = t.margin(c)
            table = []
            for key in keys(row, c, t):
                if key not in groups:
                    groups[key] = [[0] * 13 for _ in NAMES]
                    counts[key] = 0
                counts[key] += 1
                table.append(groups[key])
            for i, bits in enumerate(masks):
                a = bits.bit_count()
                err = (n - a if g > 0 else a) if g else 0
                gross = n * (p * DEN + e * (DEN // 2) + t.b) + a * t.gap
                cost = (n * max(0, -c) + a * c) * (DEN // 8)
                gate = a * t.ga + (n - a) * t.gb
                risk = abs(t.avoidable(c)) * (n - a if g > 0 else a)
                spread = n * row.squares[i] - row.sums[i] ** 2
                vals = (
                    a,
                    gross,
                    gross - cost,
                    err,
                    err * abs(g),
                    err * (abs(g) * 8 >= DEN),
                    gate,
                    risk,
                    gate * sigma,
                    row.sums[i],
                    spread,
                    a * int(g == 0),
                    n * int(g == 0),
                )
                for target in table:
                    accumulator = target[i]
                    for k, term in enumerate(vals):
                        accumulator[k] += term
    out = {}
    for key, group in groups.items():
        scale = n * counts[key]
        per_method = {}
        for name, values in zip(NAMES, group, strict=True):
            (
                a,
                gross,
                net,
                err,
                regret,
                severe,
                gate,
                risk,
                impulse,
                score,
                spread,
                ties,
                n_ties,
            ) = values
            per_method[name] = {
                "choose_a": a / scale,
                "gross": gross / (scale * DEN),
                "net": net / (scale * DEN),
                "regret": regret / (scale * DEN),
                "hit": (scale - err) / scale,
                "severe": severe / scale,
                "gate": gate / (scale * DEN),
                "avoidable": risk / (scale * DEN),
                "gate_and_impulse": gate / (scale * DEN * 8),
                "gate_and_live_impulse": impulse / (scale * DEN * 8),
                "tie_choices_a": ties,
                "tie_decisions": n_ties,
                "mean_reported_gap": score / (scale * TICKS)
                if name != "Cheap"
                else None,
                "within_cell_variance": spread / (scale * n * TICKS**2)
                if name != "Cheap"
                else None,
            }
        out[key] = {"cells": counts[key], "methods": per_method}
    return out


def centers(blocks):
    """Descriptive only. Count each observation once, without duplicates for p or e."""
    n = len(blocks.block)
    out = []
    i = NAMES.index("I.All")
    for row in blocks.rows:
        sigma, p, e = row.variant
        if p != -1 or e != 0:
            continue
        t = truth(*row.scene)
        g = F(t.gap, DEN)
        c2, minimum, factor = center_reference(*row.scene, sigma)
        mse = (
            F(row.squares[i], n * TICKS**2) - 2 * g * F(row.sums[i], n * TICKS) + g * g
        )
        # The signed error is e. The best e solves -1/2-e=c2.
        offset = F(-1, 2) - c2
        excess = mse - minimum
        interval = None
        if excess >= 0:
            half = sqrt_up(excess / factor)
            interval = [lower(offset - half), upper(offset + half)]
        out.append(
            {
                "scene": row.scene,
                "shock": sigma,
                "all_empirical_mse": float(mse),
                "optimal_center_minus_shift": float(c2),
                "minimum_variance": float(minimum),
                "mid_better_signed_e": interval,
                "mid_theory_at_minus_half_zero_plus_half": [
                    float(minimum + factor * (offset - F(d, 2)) ** 2)
                    for d in (-1, 0, 1)
                ],
            }
        )
    return out


def geometry_table():
    data = []
    for scene in SETTINGS:
        t = truth(*scene)
        for c in COSTS:
            m = t.margin(c)
            data.append(
                {
                    "scene": scene,
                    "cost_eighths": c,
                    "margin": str(F(m, DEN)),
                    "gate_difference": str(F(t.ga - t.gb, DEN)),
                    "continuous_sign_uncertain": abs(m) * 6 * 65536**2
                    <= scene[1] * DEN,
                    "near_tie": abs(m) * 1024 <= DEN,
                    "severe_boundary": abs(abs(m) - DEN // 8) * 1024 <= DEN,
                }
            )
    return data
