"""Separate the shared benchmark from minimal deployment and matched retention."""

from itertools import product

import audit
import tables
from records import (
    BUDGETS,
    EXCHANGED,
    FIXED,
    LOSSES,
    PANELS,
    RULES,
    TABLES,
    TASKS,
    checkpoints,
    require,
)

HEADER = 4 + 8 * 8
READS = 9


def expense(task, end, method):
    _, _, truth = audit.oracle(task)
    parameters = (len(truth) + 1) * 127 + max(map(len, truth)) * 128
    model = parameters * 4
    batch = TASKS[task]
    peer = method in EXCHANGED
    early = method.isdecimal() and int(method) < end
    steps = int(method) if early else end
    match_probes = len(checkpoints(end))
    local = method in RULES and method not in FIXED and not peer
    forwards = READS if method == "nine" else 1
    # Scoring a mean needs another forward. A checkpoint or Q ensemble reuses measured predictions.
    extra = int(not method.isdecimal() and method != "nine")
    probe_bytes = coefficients = header = 0
    if method in RULES:
        accumulator = 8 * parameters
        header = HEADER
        probe_bytes = audit.checkpoint_bytes(task, method) - header - accumulator
    elif method in TABLES or method == "direct":
        accumulator = 8 * parameters
        coefficients = int(method in TABLES) * READS * 8
    elif method == "nine":
        accumulator = model * (READS - 1)
    else:
        require(
            method.isdecimal() and int(method) in checkpoints(end), "unknown checkpoint"
        )
        accumulator = 0

    return {
        "matched_rows": batch * end,
        "matched_probes": match_probes,
        "extra_evaluations": extra,
        "matched_peer_rows": batch * end if peer else 0,
        "matched_peer_probes": match_probes if peer else 0,
        "solo_rows": steps * batch,
        "solo_probes": READS if local else 0,
        "peer_rows": batch * end if peer else 0,
        "peer_probes": READS if peer else 0,
        "model_or_sum_bytes": accumulator,
        "probe_bytes": probe_bytes,
        "table_bytes": coefficients,
        "format_bytes": header,
        "solo_payload": accumulator + probe_bytes + coefficients,
        "continued_payload": accumulator + probe_bytes + coefficients + model * early,
        "forwards": forwards,
        "inference_bytes": forwards * model,
    }


def matrix():
    rows = []
    for task, end in product(TASKS, BUDGETS):
        names = (*map(str, sorted(checkpoints(end))), *RULES, *TABLES, "direct", "nine")
        for method in names:
            cost = expense(task, end, method)
            rows.append((task, end, method, *cost.values()))
    return tables.table("task end method " + " ".join(cost), rows)


def panels(pairs):
    rows = []
    for panel, seeds in (*PANELS.items(), ("integer", pairs * 2)):
        end = max(BUDGETS)
        sampled = seeds * sum(TASKS.values()) * end
        fits = seeds * len(TASKS) * len(LOSSES)
        probes = len(set().union(*map(checkpoints, BUDGETS)))
        means = len(RULES) + 1 + (0 if panel == "development" else len(TABLES))
        additional = len(BUDGETS) * means
        scored = sum(len(checkpoints(t)) + means + 1 for t in BUDGETS)
        rows.append(
            (
                panel,
                seeds,
                fits,
                end * fits,
                sampled,
                sampled * len(LOSSES),
                fits * probes,
                fits * additional,
                fits * (probes + additional),
                fits * scored,
            )
        )
    return tables.table(
        "panel seeds fits updates sampled_transitions training_rows probe_calls "
        "averaged_calls outside_training_calls scored_policies",
        rows,
    )
