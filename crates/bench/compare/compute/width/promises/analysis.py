"""Selection, information ceilings, paired comparisons, and stopping rules."""

import math
import statistics as st
from fractions import Fraction
from itertools import product

from evidence import FIXED, READS
from world import require

REFS = ["T16", "fixed", "Z", "I", "A", "KN", "special"]


def rows(data, task, b=0):
    return [s for s in data if s.task == task and (not b or s.b == b)]


def choose(data):
    result = {}
    for t, b in product("LF", (32, 128)):
        block = rows(data, t, b)
        require(len(block) == 128, "panel size")

        def score(name, block=block):
            loss = sum(
                Fraction(max(s.y.values()) - s.y[s.rows[name].action], s.span or 1)
                for s in block
            )
            return loss, name != "T16", sum(s.rows[name].work[0] for s in block), name

        fixed = min(FIXED, key=score)
        special = min(["B1", "B4"], key=score) if t == "L" else "AB"
        result[t, b] = (fixed, special)
    return result


def selection(chosen, advance):
    return "task\tB\tfixed\tspecial\tadvance\n" + "".join(
        f"{task}\t{b}\t{a}\t{h}\t{int(advance)}\n"
        for (task, b), (a, h) in chosen.items()
    )


def action(s, chosen, name):
    if name in READS:
        return s.rows["T16"].actions[name]
    if name in ("fixed", "special"):
        name = chosen[s.task, s.b][int(name == "special")]
    return s.rows[name].action


def per_case(block, fn):
    # Within a task every input contributes eight equally weighted settings.
    require(len(block) == 256, "incomplete task")
    return [sum(fn(s) for s in block if s.i == i) / 8 for i in range(32)]


def improve(s, chosen, name="T16"):
    return Fraction(
        s.y[s.rows["T16"].actions["PN"]] - s.y[action(s, chosen, name)], s.span or 1
    )


def ceiling(s):
    t = s.rows["T16"]
    return (max(s.y[a] for a in t.leaders) - s.y[t.action]) / (s.span or 1)


def development(data):
    out = {}
    for task in "LF":
        group = rows(data, task)
        baseline = st.fmean(s.regret(s.rows["T16"].action) for s in group)
        possible = per_case(group, ceiling)
        varied = sum(
            max(s.y.values()) != min(s.y.values())
            for s in group
            if (s.b, s.p, s.v) == (32, 0, 0)
        )
        movable = sum(x > 0 for x in possible)
        gain = float(sum(improve(s, None) for s in group) / len(group))
        enough = (
            varied >= 8
            and movable >= 4
            and baseline > 0
            and st.fmean(possible) >= 0.05 * baseline
        )
        out[task] = (varied, movable, baseline, st.fmean(possible), gain, int(enough))
    advance = all(x[-1] for x in out.values()) and any(x[-2] > 0 for x in out.values())
    return advance, out


def critical():
    # Substitute t = sqrt(31) tan(x) in the t density, leaving cos(x)^30.
    def integral(x):
        total = x
        for n in range(2, 31, 2):
            total = ((n - 1) * total + math.sin(x) * math.cos(x) ** (n - 1)) / n
        return total

    a, b = 0, math.pi / 2
    target = integral(b) * (1 - 0.05 / 14)
    for _ in range(60):
        c = (a + b) / 2
        if integral(c) < target:
            a = c
        else:
            b = c
    return math.sqrt(31) * math.tan(b)


def compare(group, chosen, ref):
    d = per_case(group, lambda s: improve(s, chosen, ref))
    wins = sum(x > 0 for x in d)
    losses = sum(x < 0 for x in d)
    n = wins + losses
    sign = min(1, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return float(sum(d) / 32), st.stdev(d) / math.sqrt(32), wins, losses, sign


def harm(group, chosen, ref):
    loss = set()
    gain = set()
    changed = tied = tied_loss = better = worse = severe = bonus = 0
    worst = 0
    for s in group:
        a = action(s, chosen, ref)
        t = s.rows["T16"]
        b = t.actions["PN"]
        is_tied = len(t.leaders) > 1
        delta = s.y[b] - s.y[a]
        changed += int(a != b)
        tied += int(is_tied)
        better += int(delta > 0)
        worse += int(delta < 0)
        worst = max(worst, -delta)
        if delta and (abs(delta) == 2 if s.task == "F" else 4 * abs(delta) >= s.span):
            if delta > 0:
                bonus += 1
                gain.add(s.i)
            else:
                loss.add(s.i)
                severe += 1
                tied_loss += int(is_tied)
    return loss, gain, (changed, better, worse, tied, tied_loss, severe, bonus, worst)


def elapsed(group, name):
    return sum(
        s.rows["T16"].more[0] if name == "PN" else s.rows["T16"].ns for s in group
    )


def route_gain(group):
    # Compare actual costs on executable plans. The optimal labels do not enter.
    def difference(s):
        t = s.rows["T16"]
        return t.scores[t.actions["PN"]][1] - t.scores[s.rows["A"].action][6]

    return st.fmean(difference(s) for s in group)


def gate(data, chosen, stage, emit):
    agg = []
    passed = True
    q = critical()
    for t in "LF":
        group = rows(data, t)
        baseline = st.fmean(s.regret(s.rows["T16"].action) for s in group)
        all_loss = set()
        meets = True
        native = [s.rows["T16"] for s in group]
        base_read = sum(r.more[5] for r in native)
        new_read = sum(r.more[6] for r in native)
        gains = [
            float(sum(improve(s, None) for s in group if s.b == b) / 128)
            for b in (32, 128)
        ]
        for ref in REFS:
            mean, se, wins, losses, sign = compare(group, chosen, ref)
            lose, gain, risk = harm(group, chosen, ref)
            all_loss.update(lose)
            good = mean >= 0 and len(lose) <= 1
            if ref == "T16":
                agg.append((mean, se))
                good &= (
                    baseline > 0
                    and mean >= 0.05 * baseline
                    and wins + losses >= 4
                    and len(lose) <= len(gain)
                    and min(gains) >= 0
                )
            changed, better, worse, tied, tied_loss, severe, bonus, _ = risk
            emit(
                "pairs",
                stage,
                t,
                ref,
                mean,
                se,
                mean - q * se,
                mean + q * se,
                wins,
                losses,
                sign,
                int(se == 0),
                len(lose),
                len(gain),
                *risk,
                max(0.0, float(max(-improve(s, chosen, ref) for s in group))),
                int(wins + losses < 4),
                better - bonus if t == "F" else "-",
                worse - severe if t == "F" else "-",
                severe / len(group),
                tied_loss / tied if tied else "-",
                severe / changed if changed else "-",
                int(good),
            )
            if risk[-1]:
                for s in group:
                    old = action(s, chosen, ref)
                    new = s.rows["T16"].actions["PN"]
                    if s.y[old] - s.y[new] == risk[-1]:
                        emit(
                            "examples",
                            stage,
                            t,
                            ref,
                            s.i,
                            s.b,
                            s.p,
                            s.v,
                            old,
                            new,
                            s.y[old],
                            s.y[new],
                            max(s.y.values()),
                            s.span,
                        )
                        break
            meets &= good
        delta = route_gain(group) if t == "L" else 0
        ratio = elapsed(group, "PN") / elapsed(group, "ON")
        meets &= ratio <= 1.05 and delta >= 0
        emit(
            "gates",
            stage,
            t,
            len(all_loss),
            baseline,
            0.05 * baseline,
            *gains,
            new_read / base_read,
            (new_read - base_read) / len(group),
            delta if t == "L" else "-",
            ratio,
            ratio + sum(s.rows["T16"].more[2] for s in group) / elapsed(group, "ON")
            if t == "L"
            else "-",
            int(meets),
        )
        passed &= meets
    combined = sum(g for g, _ in agg) / 2
    se = math.hypot(*(x for _, x in agg)) / 2
    return combined, se, int(passed and combined > se)
