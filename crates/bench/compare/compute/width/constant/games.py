"""Replay complete Othello and five-by-five Hex games without the search engine."""

from struct import pack

# A sentinel border lets a capture ray stop at a board edge without wrapping.
SQUARES = tuple(11 + 10 * row + col for row in range(8) for col in range(8))
PASS = 64


def _flips(board, square, player):
    if board[square]:
        return []
    flips = []
    for step in (-11, -10, -9, -1, 1, 9, 10, 11):
        end = square + step
        while board[end] == -player:
            end += step
        if board[end] == player:
            flips.extend(range(square + step, end, step))
    return flips


def _othello(moves):
    board = [2] * 100
    for square in SQUARES:
        board[square] = 0
    board[SQUARES[28]] = board[SQUARES[35]] = 1
    board[SQUARES[27]] = board[SQUARES[36]] = -1
    player, passes = 1, 0
    for turn, action in enumerate(moves, 1):
        if passes == 2:
            raise ValueError("move after two Othello passes")
        if action == PASS:
            if any(_flips(board, s, player) for s in SQUARES):
                raise ValueError(f"unforced Othello pass at move {turn}")
            passes += 1
        else:
            if action > PASS:
                raise ValueError(f"invalid Othello square at move {turn}")
            square = SQUARES[action]
            flips = _flips(board, square, player)
            if not flips:
                raise ValueError(f"illegal Othello placement at move {turn}")
            board[square] = player
            for captured in flips:
                board[captured] = player
            passes = 0
        player = -player
    if passes != 2:
        raise ValueError("unfinished Othello game")
    lead = board.count(1) - board.count(-1)
    return (lead > 0) - (lead < 0)


def _spans(stones, start, axis):
    # Only the component of the newest stone can complete a connection.
    todo = [start]
    seen = {start}
    while todo:
        r, c = todo.pop()
        for cell in (
            (r - 1, c),
            (r + 1, c),
            (r, c - 1),
            (r, c + 1),
            (r - 1, c + 1),
            (r + 1, c - 1),
        ):
            if cell in stones and cell not in seen:
                seen.add(cell)
                todo.append(cell)
    return {0, 4} <= {cell[axis] for cell in seen}


def _hex(moves):
    stones = (set(), set())
    for index, action in enumerate(moves):
        side = index % 2
        cell = divmod(action, 5)
        if action >= 25 or cell in stones[0] or cell in stones[1]:
            raise ValueError(f"illegal Hex placement at move {index + 1}")
        stones[side].add(cell)
        if _spans(stones[side], cell, side):
            if index + 1 != len(moves):
                raise ValueError("move after a Hex connection")
            return 1 if side == 0 else -1
    raise ValueError("unfinished Hex game")


def check_game(case: int, moves: bytes, bits: int) -> None:
    """Validate the move bytes and the exact binary64 result for player zero."""
    if type(case) is not int or case not in range(4):
        raise ValueError("unknown game case")
    if not isinstance(moves, bytes) or not moves:
        raise ValueError("expected nonempty move bytes")
    if type(bits) is not int or not 0 <= bits < 1 << 64:
        raise ValueError("expected unsigned 64-bit result")
    value = _hex(moves) if case % 2 else _othello(moves)
    if bits.to_bytes(8, "big") != pack(">d", value):
        raise ValueError("wrong result for player zero")
