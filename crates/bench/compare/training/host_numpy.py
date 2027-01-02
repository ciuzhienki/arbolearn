"""Serve a recorded Othello network to the Rust ModelSearch driver with NumPy alone.

`host_bench.py --record FILE` loads this module. It needs neither JAX nor Pgx.
"""

from typing import NamedTuple

import burn_net
import numpy as np
from host_model import SLOTS
from panel_check import PASS, captures, replay_board
from replay_numpy import CHUNK, grade, replay_children, replay_roots
from training_record import (
    PLANE_SHAPE,
    check_features,
    check_split,
    check_value_split,
    load,
    load_weights,
    training_count,
)


class Boards(NamedTuple):
    """Black is 1 and player zero. White is -1. A finished game has no legal slots."""

    cells: np.ndarray
    player: np.ndarray
    passes: np.ndarray
    legal: np.ndarray

    def select(self, rows):
        return Boards(*(x[rows] for x in self))

    def planes(self, rows):
        cells = self.cells[rows] * self.player[rows, None]
        return np.stack([cells == 1, cells == -1], -1).reshape(-1, *PLANE_SHAPE)


def finished(cells, passes):
    """Match Pgx, which also stops on a full board or when a player has no discs left."""
    return passes >= 2 or not {-1, 0, 1} <= set(cells)


def collect(rows):
    """Turn (cells, player, consecutive passes) rows into arrays with their legal slots."""
    cells, player, passes = zip(*rows, strict=True)
    legal = np.zeros((len(rows), SLOTS), bool)
    for i, (board, mover, count) in enumerate(rows):
        if not finished(board, count):
            slots = [s for s in range(PASS) if captures(board, s, mover)]
            legal[i, slots or [PASS]] = True
    return Boards(
        np.array(cells, np.int8),
        np.array(player, np.int8),
        np.array(passes, np.int8),
        legal,
    )


def replay_histories(histories):
    return collect(
        [(*replay_board(moves), int(moves[-1:] == [PASS])) for moves in histories]
    )


def predict(params, boards):
    """Return the mover, the value for player zero, and a weight per slot, -1 if illegal."""
    out = np.full((len(boards.player), SLOTS + 2), -1, "<f4")
    out[:, 0] = boards.player == -1
    # The final score is already Black's. Replace it on every live row below.
    out[:, 1] = np.sign(boards.cells.sum(-1, dtype=np.int32))
    live = np.flatnonzero(boards.legal.any(-1))
    for start in range(0, len(live), CHUNK):
        rows = live[start : start + CHUNK]
        player, legal = boards.player[rows], boards.legal[rows]
        result = burn_net.reference(params, boards.planes(rows).astype(np.float32))
        logits = np.where(legal, result[:, :-1], -np.inf)
        weights = np.exp(logits - logits.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        # The network scores the mover.
        out[rows, 1] = result[:, -1] * player
        out[rows, 2:] = np.where(legal, weights, -1)
    return out


class Resident:
    """Keep every position of a group. Implements the same interface as the JAX evaluator."""

    temp_bytes = None

    def __init__(self, params, roots, budget, rows):
        self.params = params
        self.batch = len(roots.player)
        self.capacity = self.batch * (budget + 1)
        self.requests = np.empty((rows, 2), np.int32)
        self.pool = Boards(
            *(np.zeros((self.capacity, *x.shape[1:]), x.dtype) for x in roots)
        )
        self.pool_bytes = sum(x.nbytes for x in self.pool)
        self.used = 0

    def _store(self, boards):
        stop = self.used + len(boards.player)
        for stored, values in zip(self.pool, boards, strict=True):
            stored[self.used : stop] = values
        self.used = stop
        return predict(self.params, boards)

    def start(self, roots):
        if len(roots.player) != self.batch or not roots.legal.any(-1).all():
            raise ValueError(f"expected {self.batch} nonterminal roots")
        self.used = 0
        return self._store(roots)

    def _child(self, row, parent, action):
        if not 0 <= parent < self.used:
            raise ValueError(f"request {row}: unknown parent {parent}")
        if not 0 <= action < SLOTS:
            raise ValueError(f"request {row}: action {action} outside the board")
        legal = self.pool.legal[parent]
        if not legal.any():
            raise ValueError(f"request {row}: parent {parent} is terminal")
        if not legal[action]:
            raise ValueError(
                f"request {row}: illegal action {action} at parent {parent}"
            )
        cells = self.pool.cells[parent].tolist()
        player = int(self.pool.player[parent])
        if action == PASS:
            return cells, -player, int(self.pool.passes[parent]) + 1
        for square in (action, *captures(cells, action, player)):
            cells[square] = player
        return cells, -player, 0

    def step(self, requests):
        pairs = np.asarray(requests)
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or not np.issubdtype(pairs.dtype, np.integer)
            or burn_net._contains_bool(requests, 2)
        ):
            raise ValueError("expected integer pairs of parent and action")
        count = len(pairs)
        if not 0 < count <= len(self.requests) or self.used + count > self.capacity:
            raise ValueError("recurrent request exceeds the state pool or batch limit")
        # Check the whole batch before storing any child.
        children = [self._child(i, *pair) for i, pair in enumerate(pairs.tolist())]
        return self._store(collect(children))


def load_holdout(path):
    """Return the final weights, the held-out roots, and a mask of their optimal moves."""
    data = load(path)
    params, _ = load_weights(data, "final")
    split = training_count(data)
    positions = data["positions"]
    planes = replay_roots(positions)
    features = check_features(data["features"], planes, "features", "NumPy")
    check_split(features, split)
    test = positions[split:]
    try:
        # This also compares the recorded moves with the legal set of each root.
        scores, priors = grade(test, features[split:], params)
    except ValueError as error:
        raise ValueError(f"holdout starting at position {split}: {error}") from error
    children, _ = replay_children(positions, planes, split)
    # A tree schedule can also replace its root labels with independent
    # value positions. Check those boards against both roots and children.
    if "value_positions" in data:
        extra = data["value_positions"]
        boards = replay_histories([p["moves"] for p in extra])
        for i, row in enumerate(extra):
            if np.flatnonzero(boards.legal[i]).tolist() != [
                a for a, _ in row["values"]
            ]:
                raise ValueError(f"wrong legal moves at value position {i}")
        check_value_split(boards.planes(slice(None)), planes, children)
    best = scores == scores.max(-1, keepdims=True)
    print(
        f"CPU NumPy {np.__version__} float64, trainer={data['trainer']} "
        f"width={data['width']} blocks={data['blocks']} "
        f"train={split} holdout={len(test)}",
        flush=True,
    )
    hits = best[np.arange(len(test)), priors.argmax(-1)].sum()
    print(f"network alone: optimal={hits}/{len(test)}", flush=True)
    return params, replay_histories([p["moves"] for p in test]), best
