"""Recreate the isolated projection variants on top of the frozen solo experiment."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = {
    "separate": (),
    "joined": ("join",),
    "rows": ("rows",),
    "mapped": ("join", "mapped"),
    "alias": ("join", "mapped", "trim"),
    "ws": ("join", "mapped", "trim", "ws"),
    "fp32": ("join",),
}
ARMS = (*VARIANTS, "jax4")


def install(work, name, apply):
    for patch in VARIANTS[name]:
        apply(work, str(HERE / patch))
    if name == "fp32":
        # Leave operand and result types unchanged. Change the compute mode
        # of the same three descriptors as the measured variant.
        for file, count in (("blas.rs", 1), ("blas/affine.rs", 2)):
            path = work / "burn/src/_cube" / file
            original = path.read_text()
            tag = "CUBLAS_COMPUTE_32F_PEDANTIC"
            if original.count(tag) != count:
                raise ValueError(f"unexpected descriptor count in {file}")
            path.write_text(original.replace(tag, "CUBLAS_COMPUTE_32F"))
