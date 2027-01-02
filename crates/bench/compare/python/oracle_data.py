"""Validate the Rust reference before allocating a device or compiling the search."""

import itertools
import json
import math

POSITIONS = 48
ACTIONS = 4
PLAYERS = 3
BUDGET = 37


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _vector(values, length, check=_number):
    return (
        isinstance(values, list) and len(values) == length and all(map(check, values))
    )


def _player_values(values):
    return _vector(values, PLAYERS)


def _check_state(i, state):
    if not (
        type(state["player"]) is int
        and 0 <= state["player"] < PLAYERS
        and type(state["chance"]) is bool
        and _vector(state["legal"], ACTIONS, lambda x: type(x) is bool)
        and _vector(
            state["child"], ACTIONS, lambda x: type(x) is int and 0 <= x < POSITIONS
        )
        and _vector(state["priors"], ACTIONS, lambda x: _number(x) and x >= 0)
        and _vector(state["discount"], ACTIONS, lambda x: _number(x) and 0 <= x <= 1)
        and _vector(state["reward"], ACTIONS, _player_values)
        and _player_values(state["value"])
    ):
        raise ValueError(f"invalid transition data for state {i}")


def root_support(state, excluded, stochastic):
    """Return the legal root slots left after any caller exclusions."""
    legal = state["legal"]
    if excluded is None:
        return legal
    support = [ok and not masked for ok, masked in zip(legal, excluded, strict=True)]
    if (
        stochastic
        and state["chance"]
        and not any(
            ok and p > 0 for ok, p in zip(support, state["priors"], strict=True)
        )
    ):
        return [False] * ACTIONS
    return support


def _check_result(i, result, state, stochastic, budget, excluded):
    legal = root_support(state, excluded, stochastic)
    chance = stochastic and state["chance"]
    played = result["action"]
    visits = result["visits"]
    if type(played) is not int or not (
        played == -1
        if chance or not any(legal)
        else 0 <= played < ACTIONS and legal[played]
    ):
        raise ValueError(f"illegal reference action for state {i}")
    expected = budget if sum(legal) > 1 or (chance and any(legal)) else 0
    if not (
        _vector(visits, ACTIONS, lambda n: type(n) is int and n >= 0)
        and sum(visits) == expected
        and all(allowed or n == 0 for allowed, n in zip(legal, visits, strict=True))
    ):
        raise ValueError(f"invalid visit counts for state {i}")
    policy = result["improved"]
    target = result["policy_value"]
    empty = any(state["legal"]) and not any(legal)
    if not (
        _vector(policy, ACTIONS)
        and all(p >= 0 and (ok or p == 0) for ok, p in zip(legal, policy, strict=True))
        and math.isclose(sum(policy), float(any(legal)), abs_tol=2e-6)
        and _vector(result["qvalues"], ACTIONS, _player_values)
        and (target is None if empty else _player_values(target))
        and _player_values(result["value"])
    ):
        raise ValueError(f"invalid reference values for state {i}")


def parse_reference(source):
    """Return states, optional visit counts, and cases with any root masks attached."""
    try:
        return _parse(source)
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError(f"invalid reference structure ({error})") from error


def _parse(source):
    lines = source.splitlines()
    if not lines:
        raise ValueError("empty reference")
    header = json.loads(lines[0])
    exclusions = None
    schedules = [(False, 0), (False, 3)]
    if isinstance(header, list):
        # Original exports contain only the 24 fixed-budget configurations.
        states, budgets = header, None
    elif (
        isinstance(header, dict)
        and type(header.get("version")) is int
        and header["version"] in (2, 3)
    ):
        states, budgets = header["states"], header["row_budgets"]
        expected = [(i * 17 + 5) % (BUDGET + 1) for i in range(POSITIONS)]
        if budgets != expected or any(type(n) is not int for n in budgets):
            raise ValueError("expected per-row budgets in state order")
        schedules.extend([(True, 0), (True, 3), (True, None)])
        if header["version"] == 3:
            exclusions = header["exclude"]
            expected = [
                [bool(i & (1 << a)) for a in range(ACTIONS)] for i in range(POSITIONS)
            ]
            if exclusions != expected or any(
                type(b) is not bool for mask in exclusions for b in mask
            ):
                raise ValueError("expected boolean exclusion masks in state order")
    else:
        raise ValueError("unsupported reference version")
    if not isinstance(states, list) or len(states) != POSITIONS:
        raise ValueError(f"expected {POSITIONS} starting states")
    for i, state in enumerate(states):
        _check_state(i, state)

    missing = set(
        itertools.product(
            (False, True),
            ("tracking", "puct", "uct"),
            ("standardized", "gumbel"),
            schedules,
            (False, True) if exclusions is not None else (False,),
        )
    )
    if len(lines) != 1 + len(missing):
        raise ValueError(f"expected a transition table and {len(missing)} search cases")
    cases = []
    for line in lines[1:]:
        case = json.loads(line)
        options = case["options"]
        variable = case["variable"] if budgets is not None else False
        masked = case["masked"] if exclusions is not None else False
        cap = options["candidates"]
        identity = (
            case["stochastic"],
            options["rule"],
            options["transform"],
            (variable, cap),
            masked,
        )
        if (
            set(options) != {"rule", "transform", "budget", "candidates"}
            or type(variable) is not bool
            or case.get("variable", False) is not variable
            or type(masked) is not bool
            or case.get("masked", False) is not masked
            or "exclude" in case
            or type(case["stochastic"]) is not bool
            or (cap is not None and type(cap) is not int)
            or type(options["budget"]) is not int
            or options["budget"] != BUDGET
            or identity not in missing
            or len(case["results"]) != POSITIONS
        ):
            raise ValueError(
                f"unexpected, duplicate or incomplete search case {identity}"
            )
        missing.remove(identity)
        if masked:
            case["exclude"] = exclusions
        for i, result in enumerate(case["results"]):
            n = budgets[i] if variable else BUDGET
            excluded = exclusions[i] if masked else None
            _check_result(i, result, states[i], case["stochastic"], n, excluded)
        cases.append(case)
    return states, budgets, cases
