"""Measure transfer of fresh and fixed root labels into a CUDA learner. Requires CuPy."""

import argparse
import statistics

import cupy as cp
import numpy as np
from _timing import milliseconds
from arbolearn_native import RootBatch


def compare(device, rows, width, repeat):
    scores = np.random.default_rng(57).standard_normal((rows, width))
    roots = RootBatch(scores, cuda=device)
    for mode, labels, options in (
        ("fresh", roots, {"temperature": 0.75}),
        ("fixed", roots.prepare(temperature=0.75), {}),
    ):
        measure(device, rows, width, repeat, mode, labels, options)


def measure(device, rows, width, repeat, mode, labels, options):
    expected = labels.targets(arrays=True, **options)
    stream = cp.cuda.Stream(non_blocking=True)

    def transfer(via_host):
        with stream:
            if via_host:
                source = labels.targets(arrays=True, **options)
                arrays = tuple(cp.asarray(x) for x in source)
            else:
                arrays = tuple(
                    cp.from_dlpack(x) for x in labels.cuda_targets(**options)
                )
            stream.synchronize()
        return arrays

    # Keep references to both host views until the upload completes. The
    # reverse copy for verification stays outside both timers.
    samples = {True: [], False: []}
    for turn in range(repeat + 3):
        for host in (turn % 2 == 0, turn % 2 != 0):
            duration, result = milliseconds(lambda host=host: transfer(host))
            if turn >= 3:
                samples[host].append(duration)
            for a, b in zip(result, expected, strict=True):
                assert a.device.id == device and a.dtype == b.dtype
                np.testing.assert_array_equal(a.get(), b)
            del result
    old, new = (statistics.median(times) for times in samples.values())
    print(
        f"mode={mode} rows={rows} width={width} bytes={sum(a.nbytes for a in expected)} "
        f"host_ms={old:.4f} dlpack_ms={new:.4f} speedup={old / new:.2f}",
        flush=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cuda", type=int, default=0)
    cli.add_argument(
        "--shape", nargs=2, action="append", type=int, metavar=("ROOTS", "ACTIONS")
    )
    cli.add_argument("--repeat", type=int, default=21)
    args = cli.parse_args()
    shapes = args.shape or [(32, 8), (4096, 64), (1024, 512), (8192, 512)]
    if args.cuda < 0 or args.repeat < 1 or min(map(min, shapes)) < 1:
        cli.error("requires a nonnegative GPU index and positive shapes and repeats")
    print(
        f"CuPy {cp.__version__} CUDA {args.cuda} f64 {args.repeat} repeats", flush=True
    )
    with cp.cuda.Device(args.cuda):
        for rows, width in shapes:
            compare(args.cuda, rows, width, args.repeat)


if __name__ == "__main__":
    main()
