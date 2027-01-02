"""Independent checks of the four deterministic tapes. Use Python 3.11 or later."""

from check import example, run
from wire import H, M, packed, reference, require


def hand_case(mode, batch):
    pkt = example(batch, mode)
    n = batch * H
    output = reference(pkt)
    tags = memoryview(output)[: 4 * n].cast("I")
    masses = memoryview(output)[4 * n : 8 * n].cast("I")
    rewards = memoryview(output)[8 * n :].cast("Q")
    reward_bits = memoryview(pkt.reward).cast("Q")
    masks = memoryview(packed(pkt)).cast("I")
    require(len(output) == 16 * n and len(masks) == n // 8)
    for i in range(batch):
        s = (i + mode) % 2
        for t in range(H):
            # The two cuts are the ticket and its successor. The action equals s.
            u = (0, 1, M - 2, M - 1)[t % 4]
            reset = (t // 31) & 1
            nxt = (s, 1 - s, reset, 0)[mode - 1]
            j = i * H + t
            require(tags[j] == 3 * s + 4 * nxt)
            require(masses[j] == (u + 1 if s else M - u))
            require(rewards[j] == reward_bits[3 * s * H + t])
            if mode == 2 and j == 0:
                require(rewards[j] == 1 << 63)
            zero, one = ((0, 1), (1, 0), (reset, reset), (0, 0))[mode - 1]
            for k, bit in enumerate((0, 1, zero, one)):
                word = masks[k * (n // 32) + j // 32]
                require(((word >> (j % 32)) & 1) == bit)
            s = nxt


if __name__ == "__main__":
    run()
    for case in range(1, 5):
        hand_case(case, 8)
    print("checked four hand cases")
