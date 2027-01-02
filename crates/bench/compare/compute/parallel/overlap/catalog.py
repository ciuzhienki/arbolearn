"""Ordered method ledger and phase constants. No access to hidden labels."""

from itertools import product
from struct import Struct

PHASES = {"dev": (256, b"overlap-dev-v1"), "main": (4096, b"overlap-v1")}
ORDINARY = [
    "Direct",
    "Pair",
    "All",
    "T",
    "U",
    "Overlap",
    "Row",
    "Zero",
    "Forecast",
    "Mid",
]
STRATA = ["Direct", "All", "Zero", "Forecast", "Mid"]
DESIGNS = {
    "I": [*ORDINARY, "Pilot", "Cross"],
    "G": ORDINARY,
    "S": STRATA,
    "SG": STRATA,
    **{code: ["Direct"] for code in ("C", "SC", "Systematic")},
    **{code: ["Residual"] for code in ("RI", "RS", "RC", "RSC", "Mirror")},
}
CODES = tuple(f"{d}.{method}" for d, methods in DESIGNS.items() for method in methods)
NAMES = (*CODES, "Cheap")
WIDTH = len(CODES)
PACKET = Struct("<8Q")
RECORD = Struct(f"<{WIDTH}i")
CHOICES = tuple(i for i, name in enumerate(NAMES) if name.endswith(".All"))
OTHERS = tuple(i for i in range(len(NAMES)) if i not in CHOICES)
PASSIVE = tuple(i for i in OTHERS if NAMES[i].startswith("I.") or NAMES[i] == "Cheap")
COMPARISONS = (
    *(("passive", CHOICES[0], j) for j in PASSIVE),
    *(("active", i, j) for i, j in product(CHOICES, OTHERS)),
)


def ledger():
    # Logical work for one isolated choice, including a baseline forecast.
    rows = {}
    for plan, methods in DESIGNS.items():
        active = plan != "I"
        for method in methods:
            conditional = method == "All"
            strat = plan in ("S", "SG")
            scored = method not in ("Direct", "Residual")
            assignment = (
                (24 if strat else 6) if conditional else 4 if method == "Pair" else 0
            )
            scores = 16 if conditional and strat else 8 if scored else 0
            rows[f"{plan}.{method}"] = {
                "active": int(active),
                "root_head_with_forecast": 1,
                "input_words_budget": 8,
                "input_words_used": (
                    2
                    if plan == "Systematic"
                    else 4
                    if plan in ("C", "SC", "RC", "RSC", "Mirror")
                    else 5
                    if plan in ("G", "SG")
                    else 8
                ),
                "inverse_calls": 4,
                "cdf_calls_for_generation": 72,
                "controller_steps": 96,
                "terminal_calls": 4,
                "center_calibration_paths_included": 2 if method == "Pilot" else 0,
                "sample_scores": 4 if method == "Pilot" else scores,
                "cdf_calls_for_slot_scores": 16 if conditional and strat else 0,
                "weighted_center_terms": 4 if method == "Overlap" else 0,
                "cross_fitted_pairs": 2 if method == "Cross" else 0,
                "assignment_products": assignment,
                "sorts": 0,
                "retries": 0,
                "offline_tuning": 0,
                "time_scope": f"shared.{plan}",
            }
    rows["Cheap"] = {
        k: "none" if k == "time_scope" else 0 for k in next(iter(rows.values()))
    }
    return rows
