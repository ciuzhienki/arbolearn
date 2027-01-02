"""Draw the four-period logs and evaluate fixed policies by integer arithmetic."""

import hashlib
import struct
from dataclasses import dataclass
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
TASKS = ("maintenance", "sale")
PHASES = {"develop": 24, "validate": 8, "screen": 64}
METHODS = ("R", "K1", "K2", "K4", "P", "S", "M")
AVAILABLE = tuple(c for c in range(12) if c // 4 != (c % 4 + 1) % 3)
UNSEEN = tuple(c for c in range(12) if c not in AVAILABLE)
SCALE = 512**2
DENOMINATOR = 8 * SCALE**4
RECORD = struct.Struct("<B384d192s3Q")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def text(rows):
    return "".join("\t".join(map(str, row)) + "\n" for row in rows)


def signed(paths, root):
    return "".join(f"{sha((root / p).read_bytes())}  {p}\n" for p in sorted(paths))


def sources():
    path = HERE / "source.sha256"
    paths = [row.split("  ")[1] for row in path.read_text().splitlines()]
    require(
        len(paths) == len(set(paths))
        and all(not Path(p).is_absolute() and ".." not in Path(p).parts for p in paths),
        "source paths",
    )
    require(signed(paths, ROOT) == path.read_text(), "source inventory")
    return sha(path.read_bytes())


def seeds(path=HERE / "seeds.tsv"):
    roots = {}
    for line in path.read_text().splitlines()[1:]:
        name, key = line.split("\t")
        roots[name] = bytes.fromhex(key)
    require(tuple(roots) == tuple(PHASES), "phase order")
    require(
        len(set(roots.values())) == 3 and all(len(k) == 32 for k in roots.values()),
        "roots",
    )
    proof = "".join(f"{sha(key)}  {name}\n" for name, key in roots.items())
    require(proof == (HERE / "commitment.sha256").read_text(), "seed commitments")
    return roots


@dataclass(frozen=True)
class Job:
    task: str
    index: int
    offsets: tuple
    shift: int
    train: tuple
    test: tuple

    @property
    def law(self):
        return self.offsets if self.task == TASKS[0] else self.offsets[:2]

    def draw(self, c, s, a, first, second):
        """Return reward in eighths and the next status, with 4 denoting termination."""
        x, y = divmod(c, 4)
        u, v, w = self.offsets
        z = self.shift
        if self.task == "maintenance":
            if a:
                success = first < 8 * (36 + 4 * y - 3 * x - 4 * z) + w
                return 1, max(0, s - 2) if success else s
            fail = 2 + 2 * s * s + x * (s + 1) + 3 * (3 - y) + 4 * z
            if first < 8 * fail + u:
                return 0, 4
            wear = second < 8 * (14 + 6 * x + 4 * (3 - y) + 4 * z) + v
            return 2, min(3, s + wear)
        if not a:
            return 2 * s + 1, 4
        if first < 8 * (2 + 2 * y + 3 * z) + u:
            return 0, 4
        rise = second < 8 * (20 + 8 * x - 4 * s - 5 * z) + v
        return 0, min(3, s + 1) if rise else max(0, s - 1)

    def samples(self, random):
        payload = bytearray(struct.pack("<H", sum(1 << c for c in self.train)))
        stream = struct.iter_unpack("<HH", random)
        for h in reversed(range(4)):
            for a in range(2):
                for c in self.train:
                    for s in range(4):
                        for _ in range(4):
                            p, q = next(stream)
                            r, nxt = self.draw(c, s, a, p % 512, q % 512)
                            payload.extend((r, 4 if h == 3 else nxt))
        require(next(stream, None) is None, "stream length")
        return bytes(payload)


def jobs(name, seed):
    for task in TASKS:
        for i in range(PHASES[name]):
            j = i % 4
            test = UNSEEN if name == "screen" else (AVAILABLE[j], AVAILABLE[j + 4])
            train = tuple(c for c in AVAILABLE if c not in test)
            key = seed + f"/backward/{name}/{task}/{i}".encode()
            raw = hashlib.shake_256(key).digest(3 + 512 * len(train))
            offsets = tuple(v % 64 for v in raw[:3])
            for z in range(2 if name == "screen" else 1):
                job = Job(task, i, offsets, z, train, test)
                yield job, job.samples(raw[3:])


def kernel(job, c, s, a, z):
    """Compute unconditional reward mass and live successor masses on the common denominator."""
    x, y = divmod(c, 4)
    u, v, w = job.offsets
    live = [0] * 4
    if job.task == "sale":
        survival = 512 - (16 + 16 * y + 24 * z + u)
        up = 160 + 64 * x - 32 * s - 40 * z + v
        require(0 < survival < 512 and 0 < up < 512, "offer probabilities")
        if a == 0:
            return (2 * s + 1) * SCALE, ()
        live[min(s + 1, 3)] += survival * up
        live[max(s - 1, 0)] += survival * (512 - up)
        reward = 0
    elif a == 1:
        recover = 288 + 32 * y - 24 * x - 32 * z + w
        require(0 < recover < 512, "service probability")
        live[max(0, s - 2)] += 512 * recover
        live[s] += 512 * (512 - recover)
        reward = SCALE
    else:
        failure = 88 + 16 * s * s + 8 * x * s + 8 * x - 24 * y + 32 * z + u
        wear = 208 + 48 * x - 32 * y + 32 * z + v
        require(0 < failure < 512 and 0 < wear < 512, "running probabilities")
        live[s] += (512 - failure) * (512 - wear)
        live[min(s + 1, 3)] += (512 - failure) * wear
        reward = 2 * 512 * (512 - failure)
    return reward, tuple((i, p) for i, p in enumerate(live) if p)


@cache
def transitions(job, z):
    return tuple(
        (c, tuple(tuple(kernel(job, c, s, a, z) for a in range(2)) for s in range(4)))
        for c in job.train + job.test
    )


def score(job, z, policy):
    """Evaluate each reachable context with a shared integer denominator."""
    starts = {}
    for c, rows in transitions(job, z):
        future = [0] * 4
        weight = 1
        for h in reversed(range(4)):
            new = []
            for s, actions in enumerate(rows):
                r, live = actions[policy[48 * h + 4 * c + s]]
                new.append(r * weight + sum(p * future[i] for i, p in live))
            future = new
            weight *= SCALE
        require(all(0 <= q <= DENOMINATOR for q in future), "return bounds")
        starts[c] = future
    test = tuple(q for c in job.test for q in starts[c])
    seen = sum(sum(starts[c]) for c in job.train)
    return (
        sum(test) / (DENOMINATOR * len(test)),
        seen / (DENOMINATOR * 4 * len(job.train)),
        test,
    )
