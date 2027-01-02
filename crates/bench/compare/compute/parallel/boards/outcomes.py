"""Aggregate model diagnostics over complete games. Keep engineering gates separate."""

from collections import defaultdict
from itertools import product
from statistics import fmean, stdev

from plans import BETA, GAMES, TURNS, K
from positions import BETAS, COUNTS, expect

PHASES = ("early", "middle", "late")
TOL = 2e-11


def slices(rows):
    expect(len(TURNS) == len(PHASES), "phase definitions")
    for phase, name in enumerate(PHASES):
        yield name, [r for r in rows if r["phase"] == phase]
    yield "all", rows


def means(items):
    return {name: fmean(r[name] for r in items) for name in items[0]}


def game_effect(rows):
    """Use games as units. A phase contributes just once to each game."""
    samples = defaultdict(list)
    for r in rows:
        samples[r["game"]].append(r["quality"]["target"]["gain"])
    expect(
        len(samples) == GAMES and all(len(v) == len(PHASES) for v in samples.values()),
        "clusters",
    )
    values = [fmean(v) for v in samples.values()]
    point = fmean(values)
    se = stdev(values) / GAMES**0.5
    return {
        "games": GAMES,
        "mean": point,
        "se": se,
        "low": point - 2.132 * se,
        "high": point + 2.132 * se,
        "worst_game": min(values),
        "best_game": max(values),
    }


def quality(key, rows):
    # The signs of both contrasts refer to the current policy minus the comparator.
    for name in rows[0]["quality"]:
        entries = [r["quality"][name] for r in rows]
        vs_mode = [r["vs_mode"] for r in entries]
        vs_target = [
            item["value"] - r["quality"]["target"]["value"]
            for item, r in zip(entries, rows, strict=True)
        ]
        yield {
            **key,
            "policy": name,
            **means(entries),
            "beat_mode": sum(x > TOL for x in vs_mode),
            "lost_mode": sum(x < -TOL for x in vs_mode),
            "severe": sum(x < -0.1 - TOL for x in vs_mode),
            "worst_mode": min(vs_mode),
            "vs_target": fmean(vs_target),
            "beat_target": sum(x > TOL for x in vs_target),
            "lost_target": sum(x < -TOL for x in vs_target),
            "worst_target": min(vs_target),
            "best_target": max(vs_target),
        }


def labels(key, rows):
    for name in rows[0]["learning"]:
        entries = [r["learning"][name] for r in rows]
        diffs = [
            v["mse"] - r["learning"]["tickets"]["mse"]
            for v, r in zip(entries, rows, strict=True)
        ]
        yield {
            **key,
            "label": name,
            **means(entries),
            "worst": max(r["mse"] for r in entries),
            "worse": sum(x > TOL for x in diffs),
            "better": sum(x < -TOL for x in diffs),
            "min_change": min(diffs),
            "max_change": max(diffs),
        }


def reference(key, rows):
    entries = [r["budget"] for r in rows]
    return {
        **key,
        **means(entries),
        "min_legal": min(r["legal"] for r in entries),
        "max_legal": max(r["legal"] for r in entries),
        "min_requests": min(r["successor_requests"] for r in entries),
        "max_requests": max(r["successor_requests"] for r in entries),
        "max_fraction": max(r["fraction"] for r in entries),
        "max_tv": max(r["tv"] for r in entries),
        "max_error": max(r["q_round"] for r in entries),
        "max_proposals": max(r["proposals"] for r in entries),
    }


def analyze(records):
    tables = defaultdict(list)
    selection = {}
    for beta, k in product(BETAS, COUNTS):
        panel = [r for r in records if (r["beta"], r["k"]) == (beta, k)]
        expect(
            sorted((r["game"], r["phase"]) for r in panel)
            == list(product(range(GAMES), range(len(PHASES)))),
            "incomplete panel",
        )
        for phase, rows in slices(panel):
            key = {"beta": beta, "k": k, "phase": phase, "roots": len(rows)}
            tables["quality"].extend(quality(key, rows))
            tables["learning"].extend(labels(key, rows))
            tables["budget"].append(reference(key, rows))
        if (beta, k) == (BETA, K):
            selection = direct(panel)
            tables["effect"].append(game_effect(panel))
    return dict(tables), selection


def direct(panel):
    def strong(rows):
        return int(fmean(r["quality"]["target"]["gain"] for r in rows) >= 0.001)

    phases = sum(strong(rows) for name, rows in slices(panel) if name != "all")
    error = means([r["learning"]["tickets"] for r in panel])["mse"]
    alternatives = ("importance", "mixture", "prefix", "label", "interpolate")
    tests = {
        name: int(fmean(r["learning"][name]["mse"] for r in panel) - error > TOL)
        for name in alternatives
    }
    return {
        "gain_phases": phases,
        "model_gate": int(phases >= 2),
        **{"beats_" + key: v for key, v in tests.items()},
        "learning_gate": int(all(tests.values())),
    }
