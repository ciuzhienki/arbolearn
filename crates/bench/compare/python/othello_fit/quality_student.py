"""Grade final student weights on an archive's held-out Othello roots.

Use crates/bench/compare/{python,training} on PYTHONPATH. Every arm uses the same double-precision NumPy forward pass, original orientations, and solver scores relative to the mover. This is a direct policy check without tree search.
"""

import math
from itertools import combinations


def _panel(record):
    import burn_net
    from replay_numpy import replay_children, replay_roots
    from training_record import (
        check_features,
        check_split,
        check_value_split,
        training_count,
    )

    split = training_count(record)
    positions = record["positions"]
    planes = replay_roots(positions)
    features = check_features(record["features"], planes, "features", "NumPy")
    check_split(planes, split)
    # Replay also checks the recorded legal actions and detects training children that reappear in the holdout under a board symmetry.
    children, _ = replay_children(positions, planes, split)
    if "value_positions" in record:
        check_value_split(replay_roots(record["value_positions"]), planes, children)
    scores = [dict(p["values"]) for p in positions[split:]]
    legal = burn_net.legal_mask([list(row) for row in scores], len(scores))
    return scores, features.reshape(planes.shape)[split:], legal


def _predict(record, weights, features, legal):
    import burn_net
    from replay_numpy import CHUNK
    from training_record import load_weights

    params, _ = load_weights({**record, "final": weights}, "final")
    for start in range(0, len(features), CHUNK):
        batch = slice(start, start + CHUNK)
        output = burn_net.reference(params, features[batch])
        moves = burn_net.best_moves(output, legal[batch])
        yield from zip(moves.tolist(), output[:, -1].tolist(), strict=True)


def _grade(scores, predictions):
    actions, regrets, errors = [], [], []
    for row, (action, value) in zip(scores, predictions, strict=True):
        if type(action) is not int or action not in row:
            raise ValueError("illegal holdout move")
        if type(value) not in (int, float) or not -1 <= value <= 1:
            raise ValueError("invalid holdout value")
        best = max(row.values())
        actions.append(action)
        regrets.append(best - row[action])
        errors.append(abs(value - best))
    count = len(scores)
    optimal = regrets.count(0)
    regret = sum(regrets)
    return {
        "optimal": optimal,
        "optimal_rate": optimal / count,
        "regret": regret,
        "mean_regret": regret / count,
        "value_mae": math.fsum(errors) / count,
        "value_rmse": math.sqrt(math.fsum(e * e for e in errors) / count),
        "value_max_abs": max(errors),
    }, actions


def evaluate(record, arms):
    """Accept {name: fit dict or flat weight vector} for one validated archive.

    Check fit provenance with check_student.compare before grading, or supply vectors directly. Raw vectors carry no archive identity. Tied policy logits select the first legal slot. Different moves can have equal scores.
    """
    if (
        not isinstance(arms, dict)
        or not arms
        or not all(isinstance(name, str) and name for name in arms)
    ):
        raise ValueError("expected named student fits")
    scores, features, legal = _panel(record)
    grades, actions = {}, {}
    for name, model in arms.items():
        if isinstance(model, dict):
            for key in ("width", "blocks"):
                if key in model and (
                    type(model[key]) is not int or model[key] != record[key]
                ):
                    raise ValueError(f"{name} has different {key}")
            if "final" not in model:
                raise ValueError(f"missing final weights for {name}")
            model = model["final"]
        predictions = _predict(record, model, features, legal)
        grades[name], actions[name] = _grade(scores, predictions)

    pairs = []
    for left, right in combinations(arms, 2):
        differences = [
            row[a] - row[b]
            for row, a, b in zip(scores, actions[left], actions[right], strict=True)
            if a != b
        ]
        pairs.append(
            {
                "left": left,
                "right": right,
                "disagreements": len(differences),
                "disagreement_rate": len(differences) / len(scores),
                "left_better": sum(d > 0 for d in differences),
                "right_better": sum(d < 0 for d in differences),
                "equal_score_disagreements": differences.count(0),
            }
        )
    return {"holdout": len(scores), "arms": grades, "pairs": pairs}
