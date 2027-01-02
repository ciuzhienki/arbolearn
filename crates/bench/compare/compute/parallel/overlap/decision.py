"""Combine phases by access and candidate with full comparator coverage."""

from fractions import Fraction as F
from functools import cache

from boxes import bounds
from catalog import COMPARISONS, NAMES, PHASES

SATURATED = {"S.All", "SG.All"}


@cache
def active_bounds():
    out = {}
    for group, loss, gain in bounds():
        if gain >= F(1, 200):
            raise ArithmeticError("failed active gain ceiling")
        for name in group.split("/"):
            out[name + ".All"] = {"regret_lower": str(loss), "gain_upper": str(gain)}
    if set(out) != {name for name in NAMES if name.endswith(".All")}:
        raise ArithmeticError("missing analytic comparison")
    return out


def checked(report, phase):
    """Recompute pair decisions from exact endpoints, even for a blocked candidate."""
    expected = {(a, NAMES[i], NAMES[j]) for a, i, j in COMPARISONS}
    if (
        report["phase"] != phase
        or report["domain"] != PHASES[phase][1].decode()
        or report["blocks"] != PHASES[phase][0]
    ):
        raise ValueError("phase or stream mismatch")
    decisions = {}
    for scope in ("active", "passive"):
        for row in report["comparisons"][scope]:
            key = (scope, row["candidate"], row["other"])
            if key not in expected:
                raise ValueError("unexpected or duplicate comparator")
            expected.remove(key)
            if phase == "dev":
                ub = F(row["ceiling_exact"])
                if not 0 <= ub <= 1:
                    raise ValueError("invalid development bound")
                fail = key[-1] != "Cheap" and ub < F(1, 200)
                if row["exclude_for_budget_ceiling"] is not fail:
                    raise ValueError("wrong development decision")
            else:
                bounds = tuple((F(lo), F(hi)) for lo, hi in row["intervals_exact"])
                if len(bounds) != 3 or any(lo > hi for lo, hi in bounds):
                    raise ValueError("invalid main limits")
                fail = (
                    bounds[0][0] <= F(1, 200)
                    or bounds[1][1] > F(1, 40)
                    or bounds[2][1] > F(1, 400)
                )
                if row["pair_limits_met"] is not (not fail):
                    raise ValueError("wrong main decision")
            failures = decisions.setdefault(key[:2], [])
            if fail:
                failures.append(key[2])
    if expected:
        raise ValueError("missing declared comparator")
    return decisions


def qualify(dev, main=None):
    first = checked(dev, "dev")
    second = {}
    if main is not None:
        for field in ("key_sha256", "words_sha256", "ticks_sha256", "receipt_sha256"):
            if dev[field] == main[field]:
                raise ValueError(f"phase reuse of {field}")
        second = checked(main, "main")
    verdict = []
    for key, blocked in first.items():
        access, name = key
        failed = second.get(key, [])
        if access == "active":
            why = "mirror_expected_gain_ceiling"
        elif blocked:
            why = "development_ceiling"
        elif main is None:
            why = "independent_measurement_required"
        elif failed:
            why = "main_limits"
        else:
            why = "eligible_for_predictor_budget"
        verdict.append(
            {
                "access": access,
                "candidate": name,
                "reason": why,
                "expected_gain_limit": active_bounds()[name]["gain_upper"]
                if access == "active"
                else None,
                "mirror_power_ceiling": access == "active",
                "pair_ceiling": name in SATURATED,
                "eligible": why == "eligible_for_predictor_budget",
                "development_blockers": blocked,
                "main_blockers": failed if main is not None else None,
            }
        )
    return verdict
