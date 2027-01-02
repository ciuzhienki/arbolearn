"""Generate balanced repeated readouts without placing any raw seeds in Git."""

import argparse
import hashlib
from pathlib import Path

COUNTS = {"dev": 4, "validation": 8, "a": 48, "b": 48}
KEYS = {
    "dev": "1b4b98f0faedf9fbfaa373a8e688680e6fd2c58dc1d739c59ac4bfd26783894d",
    "validation": "b5b9ee4a131652ad38ccb3e770a259dbab3266c34b701f6c4a73b454857d2630",
    "a": "c3c701bd5646d8d88e5b43fe094ee390e6688577c5288e07e6414420378d24eb",
    "b": "0499adc999e6e18392029e9c67cb453d806c424564a0e3e773a3363fb6ee949c",
}
SHAPES = {
    "small": "7 8 36 f32 mixed",
    "regular": "240 8 64 f32 mixed",
    "double": "240 8 64 f64 mixed",
    "wide": "128 16 61 f32 sparse",
    "chance": "61 8 128 f32 chance",
    "chain": "60 2 96 f64 chain",
    "ties": "128 8 64 f32 ties",
    "general": "60 16 63 f64 general",
    "tiny": "31 8 1 f64 one",
    "identical": "512 4 32 f32 same",
    "piles": "60 2 1024 f64 piles",
    "shuffle": "60 2 1024 f64 shuffle",
}
TASKS = ("labels", "value", "rank", "argmax", "soft")
CHECKS = ("keep", "elite", "eps", "tilted", "empirical", "forecast", "query")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def requests(key, phase, *, fresh=False):
    require(len(key) == 32, "expected a 32-byte key")
    if not fresh:
        require(hashlib.sha256(key).hexdigest() == KEYS[phase], "unregistered key")
    for world in range(COUNTS[phase]):
        prefix = f"{phase}-{world:02d}"

        def draw(purpose, name, *, prefix=prefix):
            return hashlib.sha256(key + f"/{prefix}/{purpose}/{name}".encode()).digest()

        for name in sorted(SHAPES, key=lambda n: draw("order", n)):
            label = f"{prefix}-{name}"
            order = "0,1,1,0" if draw("side", name)[0] < 128 else "1,0,0,1"
            seed = int.from_bytes(draw("seed", name)[:8], "little")
            mode = "check" if phase in ("dev", "validation") else "warm"
            yield f"{label} {mode} {seed} {SHAPES[name]} {order}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fresh", action="store_true", help="allow new keys")
    args = parser.parse_args()
    for phase in COUNTS:
        key = (args.directory / f"{phase}.key").read_bytes()
        lines = requests(key, phase, fresh=args.fresh)
        with (args.directory / f"{phase}.in").open("x") as stream:
            for line in lines:
                print(line, file=stream)
