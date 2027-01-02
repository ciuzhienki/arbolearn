"""Options shared by the Rust refit driver and the optional reference fit."""

import math
import struct

KEYS = (
    "target_epsilon",
    "target_temperature",
    "target_optimality",
    "root_value_weight",
    "root_value_target",
    "root_value_epsilon",
    "root_value_temperature",
)


def add_arguments(parser):
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument(
        "--target-epsilon",
        type=float,
        help="mix optimal and uniform legal moves during the second fit",
    )
    targets.add_argument(
        "--target-temperature",
        type=float,
        help="softmax over legal solver scores during the second fit",
    )
    parser.add_argument(
        "--target-optimality",
        type=float,
        help="blend a hit bonus into the policy scores",
    )
    parser.add_argument(
        "--root-value-weight", type=float, help="mix root and separate value losses"
    )
    roots = parser.add_mutually_exclusive_group()
    roots.add_argument("--root-value-target", choices=("optimal", "policy", "uniform"))
    roots.add_argument("--root-value-temperature", type=float)
    roots.add_argument("--root-value-epsilon", type=float)


def validate(parser, args):
    for kind in ("target", "root_value"):
        flag = kind.replace("_", "-")
        epsilon = getattr(args, kind + "_epsilon")
        temperature = getattr(args, kind + "_temperature")
        if epsilon is not None and not 0 <= epsilon <= 1:
            parser.error(f"--{flag}-epsilon must be in [0, 1]")
        if temperature is not None and not 0 < temperature < math.inf:
            parser.error(f"--{flag}-temperature must be positive and finite")
    alpha = args.target_optimality
    if alpha is not None and (args.target_temperature is None or not 0 <= alpha <= 1):
        parser.error("--target-optimality needs a fraction and --target-temperature")
    weight = args.root_value_weight
    if weight is not None and (
        not 0 < weight < 1
        or not 0 < struct.unpack("f", struct.pack("f", weight))[0] < 1
    ):
        parser.error("--root-value-weight must be in (0, 1) in float32")
    changed = any(getattr(args, name) is not None for name in KEYS)
    if changed and args.device == "numpy":
        parser.error("changing targets needs a second fit")
    return changed


def parameters(args):
    return {
        name: getattr(args, name) for name in KEYS if getattr(args, name) is not None
    }


def labels(
    scores,
    legal,
    *,
    target_epsilon=None,
    target_temperature=None,
    target_optimality=None,
    root_value_target=None,
    root_value_temperature=None,
    root_value_epsilon=None,
    root_value_weight=None,
):
    """Take the expectation on the original outcomes, even with a ranked policy."""
    import numpy as np
    from training_record import policy_target

    policy = policy_target(
        scores,
        legal,
        epsilon=target_epsilon,
        temperature=target_temperature,
        optimality=target_optimality,
    )
    if all(
        x is None
        for x in (
            root_value_weight,
            root_value_target,
            root_value_temperature,
            root_value_epsilon,
        )
    ):
        return policy, None
    if root_value_target == "policy":
        readout = policy
    elif root_value_target == "uniform":
        readout = legal / legal.sum(-1, keepdims=True)
    else:
        readout = policy_target(
            scores,
            legal,
            epsilon=root_value_epsilon,
            temperature=root_value_temperature,
        )
    payoff = np.where(legal, scores, 0)
    return policy, (readout * payoff).sum(-1).astype(np.float32)


def single_values(data, values, root_values, weight):
    """Relabel the existing critic after validating the original record."""
    if root_values is None or weight is not None:
        return values
    if data["source"] != "roots":
        raise ValueError(
            "a separate critic needs --root-value-weight for a root target"
        )
    return root_values


def value_rows(data, policy_rows, labels):
    """D4 expansion replaces original ids with one id per draw."""
    if data["source"] == "roots":
        raise ValueError("root weighting requires separate value examples")
    if "augmentation" in data:
        return labels[policy_rows.ravel()]
    return labels
