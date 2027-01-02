"""Serve a fixed Gymnasium task to arbolearn-envs via stdio. Only protocol data uses stdout."""

import argparse
import contextlib
import math
import sys

import gymnasium as gym
import numpy as np
from gymnasium import spaces

MAX_ITEMS = 65_536
MAX_BYTES = 1 << 20


def space_fields(space):
    if isinstance(space, spaces.Discrete):
        return ["d", str(space.n)]
    flat = spaces.flatten_space(space)
    if not isinstance(flat, spaces.Box) or not 0 < flat.low.size <= MAX_ITEMS:
        raise ValueError("expected a fixed-size observation or action")
    bounds = np.column_stack((flat.low.ravel(), flat.high.ravel()))
    return ["b", str(flat.low.size), *map(str, bounds.astype(np.float32).flat)]


def legal_actions(space, info, terminal):
    if terminal or not isinstance(space, spaces.Discrete):
        return []
    if not 0 < space.n <= MAX_ITEMS:
        raise ValueError("action mask too wide")
    if "action_mask" not in info:
        return list(range(space.n))
    mask = np.asarray(info["action_mask"])
    if mask.shape != (space.n,) or not np.isin(mask, (0, 1)).all() or not mask.any():
        raise ValueError("invalid action mask")
    return np.flatnonzero(mask).tolist()


def encode(space, obs):
    if isinstance(space, spaces.Discrete):
        return [int(obs) - int(space.start)]
    values = np.asarray(spaces.flatten(space, obs), dtype=np.float32).ravel()
    if not np.isfinite(values).all():
        raise ValueError("non-finite observation")
    return values.tolist()


def decode(space, fields, legal):
    if isinstance(space, spaces.Discrete):
        (slot,) = fields
        index = int(slot)
        if index not in legal:
            raise ValueError("unavailable action")
        return int(space.start) + index
    values = np.asarray(fields, dtype=space.dtype).reshape(space.shape)
    if not np.isfinite(values).all() or not space.contains(values):
        raise ValueError("invalid control")
    return values


def send(output, parts):
    line = " ".join(map(str, parts))
    if not line.isascii() or len(line) >= MAX_BYTES or "\n" in line or "\r" in line:
        raise ValueError("invalid output frame")
    print(line, file=output, flush=True)


def serve(env, source, output):
    action = env.action_space
    obs = env.observation_space
    if not isinstance(action, spaces.Discrete) and not (
        isinstance(action, spaces.Box) and np.issubdtype(action.dtype, np.floating)
    ):
        raise TypeError("expected a Discrete or floating Box action")
    if isinstance(action, spaces.Discrete) and action.n > MAX_ITEMS:
        raise ValueError("action mask too wide")
    limit = env.spec.max_episode_steps or 0
    send(
        output,
        ["mcts-env/1", env.spec.id, limit, *space_fields(obs), *space_fields(action)],
    )
    legal = None
    sequence = 0
    while raw := source.readline(MAX_BYTES + 1):
        if len(raw) > MAX_BYTES or not raw.endswith("\n") or not raw.isascii():
            raise ValueError("invalid input frame")
        number, op, *fields = raw.split()
        sequence += 1
        if int(number) != sequence or len(fields) < 4:
            raise ValueError("invalid request")
        words, fields = fields[:4], fields[4:]
        state = [int(x) for x in words]
        if not all(0 <= w < 2**64 for w in state) or not any(state):
            raise ValueError("invalid stream")
        header = [sequence, op, *words]
        try:
            if op == "reset" and not fields:
                # Gymnasium owns its generator after this reset. Do not advance Rust's stream.
                seed = sum(w << (64 * i) for i, w in enumerate(state))
                value, info = env.reset(seed=seed)
                terminal, cut = False, False
            elif op == "step" and legal is not None:
                value, reward, terminal, cut, info = env.step(
                    decode(action, fields, legal)
                )
                if not math.isfinite(reward):
                    raise ValueError("non-finite reward")
                boundary = "t" if terminal else "x" if cut else "c"
                header.extend([boundary, float(reward), int(not terminal)])
            else:
                raise ValueError("expected reset or an action in an open episode")
            legal = legal_actions(action, info, terminal)
            send(output, [*header, *encode(obs, value), len(legal), *legal])
            if terminal or cut:
                legal = None
        except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
            legal = None
            message = " ".join(str(exc).split()).encode("ascii", "replace").decode()
            send(output, [sequence, "err", message[:1024]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr), gym.make(args.task) as env:
        serve(env, sys.stdin, sys.__stdout__)


if __name__ == "__main__":
    main()
