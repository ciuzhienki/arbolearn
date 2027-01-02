"""Expand a separately committed raw key into the one continuous input stream."""
# usage: python3 -BS inputs.py PHASE RAW_KEY SHA256 > words.bin

import argparse
import hashlib
import sys
from pathlib import Path

from catalog import PACKET, PHASES
from geometry import SETTINGS


def committed_words(phase, key_path, commitment):
    key = key_path.read_bytes()
    if len(key) != 32 or hashlib.sha256(key).hexdigest() != commitment:
        raise ValueError("expected exactly 32 committed key bytes")
    n, domain = PHASES[phase]
    return hashlib.shake_256(domain + key).digest(n * len(SETTINGS) * PACKET.size)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("key", type=Path)
    parser.add_argument("commitment", help="SHA-256 of the 32 raw key bytes")
    return parser


if __name__ == "__main__":
    args = arguments().parse_args()
    sys.stdout.buffer.write(committed_words(args.phase, args.key, args.commitment))
