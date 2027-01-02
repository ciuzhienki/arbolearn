"""Verify 19 × 19 KataGo analysis masks using exact black and white stone sets.

Assume an empty board, Black first, alternating play, and no recorded passes. The policy still includes pass. Tromp-Taylor uses positional superko and permits multi-stone suicide. Area scoring and komi 7.5 do not affect these masks. This checks neither scores nor probability calibration.

The analysis parser tolerates some illegal histories. We require every move to be legal at its root. Exact board comparisons also avoid the engine's theoretical 128-bit position hash collisions. We assume standard analysis without extra policy bans.

KataGo v1.14.1 sources
https://github.com/lightvector/KataGo/blob/v1.14.1/cpp/game/rules.cpp#L362-L371
https://github.com/lightvector/KataGo/blob/v1.14.1/cpp/game/board.cpp#L294-L314
https://github.com/lightvector/KataGo/blob/v1.14.1/cpp/game/board.cpp#L1060-L1092
https://github.com/lightvector/KataGo/blob/v1.14.1/cpp/game/boardhistory.cpp#L7-L18
https://github.com/lightvector/KataGo/blob/v1.14.1/cpp/game/boardhistory.cpp#L747-L769
https://github.com/lightvector/KataGo/blob/v1.14.1/cpp/game/boardhistory.cpp#L1013-L1033
https://github.com/lightvector/KataGo/blob/v1.14.1/cpp/command/analysis.cpp#L1079-L1093
https://github.com/lightvector/KataGo/blob/v1.14.1/cpp/game/boardhistory.cpp#L877-L885
https://github.com/lightvector/KataGo/blob/v1.14.1/docs/Analysis_Engine.md#L247
https://github.com/lightvector/KataGo/blob/v1.14.1/cpp/neuralnet/nneval.cpp#L741-L819
https://github.com/lightvector/KataGo/blob/v1.14.1/cpp/program/setup.cpp#L619-L620
https://github.com/lightvector/KataGo/blob/v1.14.1/cpp/neuralnet/desc.cpp#L1279-L1312
"""

from collections.abc import Iterable, Iterator
from decimal import Decimal
from itertools import chain

_SIZE = 19
_PASS = _SIZE**2
_FULL = (1 << _PASS) - 1
_LEFT = sum(1 << i for i in range(0, _PASS, _SIZE))
_RIGHT = _LEFT << (_SIZE - 1)
_Board = tuple[int, int]


def policy_mask(policy: Iterable[float]) -> set[int]:
    """Read raw includePolicy entries in A19 to T1 order, then pass. Legal probabilities can underflow to zero."""
    legal = set()
    count = 0
    for index, value in enumerate(policy):
        if index > _PASS:
            raise ValueError("policy too long")
        if (
            type(value) not in (float, int, Decimal)
            or (isinstance(value, Decimal) and not value.is_finite())
            or not (value == -1 or 0 <= value <= 1)
        ):
            raise ValueError(f"invalid policy entry at index {index}")
        if value != -1:
            legal.add(index)
        count += 1
    if count != _PASS + 1:
        raise ValueError("policy too short")
    return legal


def _adjacent(stones: int) -> int:
    # Mask the boundary files before horizontal shifts to prevent row wrap.
    return (
        ((stones & ~_LEFT) >> 1)
        | ((stones & ~_RIGHT) << 1)
        | (stones >> _SIZE)
        | ((stones << _SIZE) & _FULL)
    )


def _groups(stones: int, empty: int) -> tuple[dict[int, int], int]:
    """Index threatened chains by their last liberty. Mark liberties of chains with room to spare."""
    atari: dict[int, int] = {}
    safe = 0
    while stones:
        group = stones & -stones
        while True:
            adjacent = _adjacent(group)
            more = adjacent & stones & ~group
            if not more:
                break
            group |= more
        liberties = adjacent & empty
        if liberties.bit_count() == 1:
            atari[liberties] = atari.get(liberties, 0) | group
        else:
            safe |= liberties
        stones ^= group
    return atari, safe


def _plays(
    board: _Board, white: bool, seen: set[_Board]
) -> Iterator[tuple[int, _Board]]:
    """Yield legal placements and their successor boards. Pass has no successor in this corpus."""
    own, other = board[white], board[not white]
    empty = _FULL ^ (own | other)
    endangered, room = _groups(own, empty)
    targets, _ = _groups(other, empty)
    survives = room | _adjacent(empty)
    while empty:
        bit = empty & -empty
        empty ^= bit
        capture = targets.get(bit, 0)
        if capture or survives & bit:
            placed = own | bit
        else:
            # No capture or remaining liberty. The new stone and every chain it joins disappear.
            placed = own ^ endangered.get(bit, 0)
        remaining = other ^ capture
        after = (remaining, placed) if white else (placed, remaining)
        # An isolated suicide repeats the current diagram. A ko or longer cycle repeats an older position.
        if after not in seen:
            yield bit.bit_length() - 1, after


def verify_history(
    actions: Iterable[int], legal_masks: Iterable[Iterable[int]]
) -> bool:
    """Check each root, including the final one, or raise ValueError. Root zero precedes the first move.

    Each root visits each chain once and tests at most 361 placements. For T moves and N points this costs O((T+1)N) operations on N-bit boards with expected constant dictionary probes. It stores T+1 exact boards and O(N) scratch entries. Both inputs can stream.
    """
    masks = iter(legal_masks)
    end = object()
    board = (0, 0)
    seen = {board}
    for turn, action in enumerate(chain(actions, (end,))):
        if action is not end and (type(action) is not int or not 0 <= action < _PASS):
            raise ValueError(f"root {turn} requires a placement in 0..360")
        try:
            mask = next(masks)
        except StopIteration:
            raise ValueError(f"missing mask at root {turn}") from None
        declared = set()
        for index in mask:
            if type(index) is not int or not 0 <= index <= _PASS or index in declared:
                raise ValueError(f"invalid or duplicate mask entry at root {turn}")
            declared.add(index)

        legal = {_PASS}
        following = None
        for index, after in _plays(board, bool(turn % 2), seen):
            legal.add(index)
            if index == action:
                following = after
        if declared != legal:
            missing = sorted(legal - declared)
            extra = sorted(declared - legal)
            raise ValueError(f"root {turn} missing {missing}, extra {extra}")
        if action is not end:
            if following is None:
                raise ValueError(f"illegal move {action} at root {turn}")
            board = following
            seen.add(board)
    if next(masks, end) is not end:
        raise ValueError("extra mask after final root")
    return True
