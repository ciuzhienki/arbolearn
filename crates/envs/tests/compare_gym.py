"""Compare native dynamics with Gymnasium after injecting each initial physical state."""

import collections
import json
import sys

import gymnasium as gym
import numpy as np


def compare(lines, window):
    env = None
    counts = collections.Counter()
    endings = collections.Counter()
    try:
        for line in lines:
            entry = json.loads(line)
            if entry[0] == "reset":
                _, observation, reward, end = entry
                elapsed = 0
                if env is not None:
                    env.close()
                name = observation
                args = {"is_slippery": False} if name == "FrozenLake-v1" else {}
                env = gym.make(name, **args)
                obs, _ = env.reset(seed=17)
                assert (env.spec.max_episode_steps or 0) == end, (name, env.spec, end)
                if isinstance(reward, list):
                    env.unwrapped.state = np.array(
                        reward,
                        dtype=np.float32
                        if name == "MountainCarContinuous-v0"
                        else np.float64,
                    )
                else:
                    assert obs == reward
                continue
            physical, action, observation, reward, end = entry
            # Resynchronize the hidden state in windows. Keep the environment clock running.
            if isinstance(physical, list) and elapsed % window == 0:
                env.unwrapped.state = np.array(
                    physical,
                    dtype=np.float32
                    if name == "MountainCarContinuous-v0"
                    else np.float64,
                )
            elapsed += 1
            if isinstance(action, list):
                action = np.array(action, dtype=np.float32)
            assert env.action_space.contains(action)
            obs, got, terminated, truncated, _ = env.step(action)
            context = name, window, counts[name], action
            counts[name] += 1
            np.testing.assert_allclose(
                obs, observation, rtol=2e-5, atol=3e-6, err_msg=str(context)
            )
            np.testing.assert_allclose(
                got, reward, rtol=2e-5, atol=2e-6, err_msg=str(context)
            )
            boundary = "terminal" if terminated else "limit" if truncated else "more"
            assert boundary == end, (context, boundary, end)
            endings[end] += 1
    finally:
        if env is not None:
            env.close()
    assert len(counts) == 7 and endings["terminal"] and endings["limit"]
    print(gym.__version__, window, dict(counts), dict(endings), flush=True)


if __name__ == "__main__":
    trace = list(sys.stdin)
    for horizon in (1, 16, 1000):
        compare(trace, horizon)
