"""Check paired Othello panels without an engine or a dependency on OpenSpiel."""

import trials

PLAYERS = (*trials.FRESH, "open_spiel")
PASS = 64
U64 = 1 << 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def captures(board, square, player):
    """Scan each ray on a flat board, independently of the Rust bitboards."""
    if board[square]:
        return []
    row, col = divmod(square, 8)
    flips = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            line = []
            r, c = row + dr, col + dc
            while 0 <= r < 8 and 0 <= c < 8:
                at = 8 * r + c
                if board[at] != -player:
                    if board[at] == player:
                        flips.extend(line)
                    break
                line.append(at)
                r += dr
                c += dc
    return flips


def replay_board(moves):
    """Return the absolute board and the current player after validating each move."""
    board = [0] * 64
    board[28] = board[35] = 1
    board[27] = board[36] = -1
    player = 1
    for index, move in enumerate(moves):
        require(type(move) is int and 0 <= move <= PASS, f"invalid move at ply {index}")
        if move == PASS:
            require(
                (index == 0 or moves[index - 1] != PASS)
                and not any(captures(board, m, player) for m in range(64)),
                f"illegal pass at ply {index}",
            )
        else:
            flips = captures(board, move, player)
            require(flips, f"illegal move at ply {index}")
            board[move] = player
            for square in flips:
                board[square] = player
        player = -player
    return board, player


def replay(moves, empties):
    """Return every legal placement after the recorded moves."""
    board, player = replay_board(moves)
    require(board.count(0) == empties, "wrong number of empty squares")
    return {m for m in range(64) if captures(board, m, player)}


def checked_rows(panel, players):
    """Validate histories, labels, and choices before any paired comparison."""
    rows = panel["rows"]
    seed, empties = panel["seed"], panel["empties"]
    require(type(seed) is int and 0 <= seed < U64, "invalid panel seed")
    require(type(empties) is int and 2 <= empties <= 14, "unexpected empty squares")
    require(
        panel["budgets"] == [64, 256, 1024]
        and all(type(b) is int for b in panel["budgets"]),
        "unexpected budgets",
    )
    require(rows, "missing histories")
    seen = set()
    for i, row in enumerate(rows):
        # The Rust runner adds the position index with u64::wrapping_add.
        require(
            type(row["seed"]) is int and row["seed"] == (seed + i) % U64,
            "position seed",
        )
        p = row["position"]
        try:
            legal = replay(p["moves"], empties)
        except ValueError as error:
            raise ValueError(f"position {i}: {error}") from error
        moves = tuple(p["moves"])
        require(moves not in seen, "repeated history")
        seen.add(moves)
        scores = dict(p["values"])
        require(
            len(scores) == len(p["values"])
            and scores.keys() == legal
            and all(type(m) is type(v) is int for m, v in scores.items())
            and len(set(scores.values())) > 1
            and set(scores.values()) <= {-1, 0, 1},
            f"invalid WDL oracle at position {i}",
        )
        require(set(row["choices"]) == set(players), "incomplete paired panel")
        for choices in row["choices"].values():
            require(
                len(choices) == len(panel["budgets"])
                and all(type(m) is int and m in scores for m in choices),
                "illegal or missing decision",
            )
    return rows


def compare_moves(before, after):
    """Compare the five Rust adapters on the same histories, seeds, and labels."""

    def checked(panel):
        rows = panel["rows"]
        players = (
            PLAYERS if rows and "open_spiel" in rows[0]["choices"] else trials.FRESH
        )
        return checked_rows(panel, players)

    first, second = checked(before), checked(after)
    require(len(first) == len(second), "different position counts")
    for key in ("seed", "budgets", "empties"):
        require(before[key] == after[key], f"different {key}")
    changes = {}
    for a, b in zip(first, second, strict=True):
        seed = a["seed"]
        require(
            a["position"] == b["position"],
            f"different history or labels at seed {seed}",
        )
        scores = dict(a["position"]["values"])
        best = max(scores.values())
        for name in trials.FRESH:
            for budget, old, new in zip(
                before["budgets"], a["choices"][name], b["choices"][name], strict=True
            ):
                if old == new:
                    continue
                item = changes.setdefault(
                    (name, budget),
                    {
                        "library": name,
                        "budget": budget,
                        "changed": 0,
                        "gained": 0,
                        "lost": 0,
                        "first_seed": seed,
                        "before": old,
                        "after": new,
                    },
                )
                item["changed"] += 1
                item["gained"] += scores[old] != best and scores[new] == best
                item["lost"] += scores[old] == best and scores[new] != best
    return {
        "positions": len(first),
        "decisions": len(first) * len(before["budgets"]) * len(trials.FRESH),
        "changed": sum(d["changed"] for d in changes.values()),
        "changes": [changes[key] for key in sorted(changes)],
    }
