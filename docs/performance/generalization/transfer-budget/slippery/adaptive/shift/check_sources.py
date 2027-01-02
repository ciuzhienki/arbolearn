"""Verify frozen source manifests, including the three pre-extension versions."""

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
REFIT = HERE / "refit"
TAIL = REFIT / "confirm" / "tail"


def verify(study, extended=None, child=None):
    for line in (study / "collector.sha256").read_text().splitlines():
        digest, path = line.split("  ")
        data = (ROOT / path).read_bytes()
        if extended and path == f"examples/generalization/{extended}.rs":
            # Verify the appended module declaration and the exact original prefix, including its final newline.
            suffix = f'\n#[path = "{child}.rs"]\nmod {child};\n'.encode()
            if not data.endswith(suffix):
                raise ValueError(f"unexpected module extension in {path}")
            data = data[: -len(suffix)]
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{study.name}: source changed in {path}")


if __name__ == "__main__":
    verify(HERE, "correspondence", "refit")
    verify(REFIT, "refit", "tail")
    verify(TAIL, "tail", "escape")
    verify(TAIL / "escape")
